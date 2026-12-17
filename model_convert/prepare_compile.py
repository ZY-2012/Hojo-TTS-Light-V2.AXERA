#!/usr/bin/env python3
"""Pack calibration sets and generate Pulsar2 8.0 configs for Hojo V2 AX650.

    python model_convert/prepare_compile.py                 # configs only
    python model_convert/prepare_compile.py --run           # compile all
    python model_convert/prepare_compile.py --models hojo_dit_frame_cached_1 --run
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import tarfile
from pathlib import Path

import onnx

import common as C

PULSAR2 = os.environ.get("PULSAR2", "/root/.cache/magnetar/pulsar2/8.0/bin/pulsar2")
DTYPE = "U16"
WEIGHT_DTYPE = "S8"
SMOOTH_QUANT = True
PRECISION_ANALYSIS = True

SPECS = {
    "audio_vae_encode": dict(npu="NPU3", onnxsim=True, transformer=False, special="vae"),
    "spk_body": dict(npu="NPU3", onnxsim=False, transformer=False),
    "audio_vae_decode_chunk": dict(npu="NPU3", onnxsim=False, transformer=False,
                                   special="vae_stream"),
    "hojo_qwen_prefill_256": dict(npu="NPU3", onnxsim=False, transformer=True),
    "hojo_qwen_prefill_512": dict(npu="NPU3", onnxsim=False, transformer=True),
    "hojo_qwen_decode_256": dict(npu="NPU3", onnxsim=False, transformer=True),
    "hojo_qwen_decode_512": dict(npu="NPU3", onnxsim=False, transformer=True),
    "hojo_dit_frame_cached_1": dict(npu="NPU3", onnxsim=False, transformer=False),
    "hojo_dit_frame_cached_4": dict(npu="NPU3", onnxsim=False, transformer=False),
}


def io_spec(path):
    m = onnx.load(str(path), load_external_data=False)
    names, shapes = [], []
    for v in m.graph.input:
        dims = [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]
        names.append(v.name)
        shapes.append("x".join(str(d) for d in dims))
    return names, shapes


def pack(name, inputs):
    cdir = C.COMPILE_DIR / "calib_packed" / name
    cdir.mkdir(parents=True, exist_ok=True)
    out = {}
    for tensor in inputs:
        files = sorted(glob.glob(str(C.CALIB_DIR / name / tensor / "*.npy")))
        assert files, f"missing calibration for {name}/{tensor}"
        tar = cdir / f"{tensor}.tar.gz"
        with tarfile.open(tar, "w:gz") as tf:
            for f in files:
                tf.add(f, arcname=os.path.basename(f))
        out[tensor] = (str(tar), len(files))
    n = next(iter(out.values()))[1]
    assert all(v[1] == n for v in out.values()), (name, {k: v[1] for k, v in out.items()})
    return out, n


def make_config(name, spec):
    onnx_path = C.ONNX_DIR / f"{name}.onnx"
    names, shapes = io_spec(onnx_path)
    info, n = pack(name, names)
    layer_configs = [{
        "start_tensor_names": ["DEFAULT"], "end_tensor_names": ["DEFAULT"],
        "data_type": DTYPE, "weight_data_type": WEIGHT_DTYPE,
        "output_data_type": DTYPE,
    }]
    if spec.get("special") == "vae_stream":
        layer_configs += [
            {"op_types": ["Concat", "Slice"], "data_type": "FP32",
             "output_data_type": "FP32"},
        ]
        for t in names:
            if t.startswith("state_in_"):
                layer_configs.append({
                    "start_tensor_names": [t], "end_tensor_names": [t],
                    "data_type": "FP32", "output_data_type": "FP32",
                })
    cfg = {
        "input": str(onnx_path),
        "output_dir": str(C.COMPILE_DIR),
        "output_name": f"{name}.axmodel",
        "work_dir": str(C.COMPILE_DIR / "work" / name),
        "model_type": "ONNX",
        "target_hardware": "AX650",
        "npu_mode": os.environ.get("HOJO_NPU_MODE", spec["npu"]),
        "input_shapes": ";".join(f"{k}:{v}" for k, v in zip(names, shapes)),
        "onnx_opt": {
            "disable_onnx_optimization": False,
            "enable_onnxsim": bool(spec.get("onnxsim", False)),
            "model_check": True,
        },
        "quant": {
            "calibration_method": os.environ.get("HOJO_CALIB_METHOD", "MinMax"),
            "input_configs": [
                {"tensor_name": k, "calibration_dataset": info[k][0],
                 "calibration_format": "Numpy", "calibration_size": info[k][1],
                 "calibration_mean": [], "calibration_std": []}
                for k in names
            ],
            "layer_configs": layer_configs,
            "highest_mix_precision": False,
            "enable_smooth_quant": SMOOTH_QUANT,
            "precision_analysis": PRECISION_ANALYSIS,
            "precision_analysis_method": "EndToEnd",
        },
        "compiler": {"check": 0},
    }
    if spec.get("transformer"):
        cfg["quant"]["transformer_opt_level"] = 1
    path = C.COMPILE_DIR / f"pulsar2_config_{name}.json"
    path.write_text(json.dumps(cfg, indent=2))
    print(f"{name}: {n} calib samples, {len(names)} inputs -> {path}", flush=True)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    names = a.models.split(",") if a.models else list(SPECS)
    C.COMPILE_DIR.mkdir(parents=True, exist_ok=True)
    (C.COMPILE_DIR / "logs").mkdir(exist_ok=True)
    configs = [make_config(name, SPECS[name]) for name in names]
    if a.run:
        for name, cfg in zip(names, configs):
            log = C.COMPILE_DIR / "logs" / f"{name}.log"
            print(f"== build {name} (log {log})", flush=True)
            with open(log, "w") as f:
                r = subprocess.run([PULSAR2, "build", "--config", str(cfg)],
                                   stdout=f, stderr=subprocess.STDOUT)
            print("   rc", r.returncode, flush=True)
            out = subprocess.run(["tail", "-n", "5", str(log)],
                                 capture_output=True, text=True).stdout
            print(out, flush=True)


if __name__ == "__main__":
    main()

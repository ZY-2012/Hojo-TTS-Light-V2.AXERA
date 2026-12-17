#!/usr/bin/env python3
"""Shared helpers for Hojo-TTS-Light-V2 -> AX650 conversion.

The upstream inference repository (`Hojo-TTS-Light-V2-github`) imports
torchaudio / wandb at module import time.  For export/calibration on the
build host we provide tiny compatibility stubs (soundfile + scipy resample)
when those packages are absent, so the exact upstream model code is used.
"""
from __future__ import annotations

import importlib.machinery
import json
import os
import sys
import types
from math import gcd
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HF_DIR = Path(os.environ.get(
    "HOJO_HF_DIR",
    "/ai_data/AX615/hy/workspace/TTS_Train/TTS_quant/Hojo-TTS-Light-V2"))
SRC_DIR = Path(os.environ.get(
    "HOJO_SRC",
    "/ai_data/AX615/hy/workspace/TTS_Train/TTS_quant/Hojo-TTS-Light-V2-github"))
ONNX_DIR = ROOT / "export" / "onnx"
ASSET_DIR = ROOT / "export" / "assets"
EVAL_DIR = ROOT / "export" / "eval_io"
CALIB_DIR = ROOT / "calib" / "data"
COMPILE_DIR = ROOT / "compile"

# Optional local dependency directory (transformers 4.57.3 etc.)
_PYLIBS = os.environ.get("HOJO_PYLIBS", str(ROOT.parent / "hojo-v2-work" / "pylibs"))
if os.path.isdir(_PYLIBS) and _PYLIBS not in sys.path:
    sys.path.insert(0, _PYLIBS)

# Static deployment shapes
REF_SAMPLES = 115200              # 4.8 s @ 24 kHz = 60 latent frames
REF_FRAMES = REF_SAMPLES // 1920  # 60
SPK_FRAMES = 8 * 16000 // 160 + 1  # 801 log-mel frames (torch.stft center=True)
PREFILL_BUCKETS = (256, 512)
DECODE_CAPACITIES = (256, 512)
VAE_HOP = 1920
SR = 24000
SPK_SR = 16000
LM_LAYERS = 7
LM_KV_HEADS = 4
LM_HEAD_DIM = 128
LM_HIDDEN = 1024
LATENT_DIM = 64


def install_stubs():
    if "torchaudio" not in sys.modules:
        try:
            import torchaudio  # noqa: F401
        except Exception:
            import soundfile as sf
            import torch

            ta = types.ModuleType("torchaudio")
            ta.__spec__ = importlib.machinery.ModuleSpec("torchaudio", None)
            fa = types.ModuleType("torchaudio.functional")
            fa.__spec__ = importlib.machinery.ModuleSpec("torchaudio.functional", None)

            def resample(wav, sr, new_sr):
                from scipy.signal import resample_poly

                a = wav.detach().cpu().numpy()
                shape = a.shape
                a2 = a.reshape(-1, shape[-1])
                g = gcd(int(sr), int(new_sr))
                out = np.stack([
                    resample_poly(x, int(new_sr) // g, int(sr) // g) for x in a2
                ])
                return torch.from_numpy(out.astype(np.float32)).to(
                    device=wav.device).reshape(*shape[:-1], out.shape[-1])

            def load(path):
                data, sr = sf.read(str(path), dtype="float32", always_2d=True)
                return torch.from_numpy(data.T.copy()), sr

            ta.functional = fa
            fa.resample = resample
            ta.load = load
            sys.modules["torchaudio"] = ta
            sys.modules["torchaudio.functional"] = fa
    if "wandb" not in sys.modules:
        try:
            import wandb  # noqa: F401
        except Exception:
            wb = types.ModuleType("wandb")
            wb.__spec__ = importlib.machinery.ModuleSpec("wandb", None)
            wb.init = lambda *a, **k: None
            wb.log = lambda *a, **k: None
            wb.config = {}
            sys.modules["wandb"] = wb
    if "absl" not in sys.modules:
        try:
            import absl.logging  # noqa: F401
        except Exception:
            absl = types.ModuleType("absl")
            alog = types.ModuleType("absl.logging")
            alog.INFO = 0
            alog.WARNING = 1
            alog.ERROR = 2
            alog.set_verbosity = lambda *a, **k: None
            alog.info = lambda *a, **k: None
            alog.warning = lambda *a, **k: None
            absl.logging = alog
            sys.modules["absl"] = absl
            sys.modules["absl.logging"] = alog


def setup_paths():
    install_stubs()
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    if str(SRC_DIR / "onnx") not in sys.path:
        sys.path.insert(0, str(SRC_DIR / "onnx"))


def load_model(device="cpu", float32=True):
    """Load the upstream HF split checkpoint through the official loader."""
    setup_paths()
    import torch
    from types import SimpleNamespace
    from model.hf_load import load_model_from_hf

    args = SimpleNamespace(
        diffusion_steps=1, cfg_strength=0.0, sway_coefficient=0.0,
        checkpoint_path=str(HF_DIR), model_checkpoint=str(HF_DIR),
    )
    model = load_model_from_hf(HF_DIR, args, torch.device(device))
    if float32:
        model = model.to(dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_vae():
    setup_paths()
    import torch
    from safetensors.torch import load_file
    from model.audio_codec.model.audio_vae import AudioVAE

    folder = HF_DIR / "cuda" / "audio_vae"
    cfg = json.loads((folder / "config.json").read_text())
    cfg.pop("component", None)
    vae = AudioVAE(**cfg).eval().float()
    vae.load_state_dict(load_file(str(folder / "model.safetensors")), strict=True)
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae


def load_speaker():
    setup_paths()
    import torch
    from safetensors.torch import load_file
    from model.audio_codec.model.speaker_encoder import FbankECAPAEncoder

    folder = HF_DIR / "cuda" / "speaker_encoder"
    cfg = json.loads((folder / "config.json").read_text())
    cfg.pop("component", None)
    spk = FbankECAPAEncoder(**cfg).eval().float()
    spk.load_state_dict(load_file(str(folder / "model.safetensors")), strict=True)
    for p in spk.parameters():
        p.requires_grad_(False)
    return spk


def load_audio(path, target_sr=SR):
    import soundfile as sf
    from scipy.signal import resample_poly

    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if int(sr) != int(target_sr):
        g = gcd(int(sr), int(target_sr))
        wav = resample_poly(wav, int(target_sr) // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(wav, dtype=np.float32)


def repeat_past_min_seconds(wav16, min_seconds=2.0):
    threshold = int(min_seconds * SPK_SR)
    if len(wav16) < threshold:
        reps = int(np.ceil((threshold + 1) / len(wav16)))
        wav16 = np.tile(wav16, reps)
    return wav16


def cosine(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def snr_db(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(10 * np.log10(np.sum(a * a) / (np.sum((a - b) ** 2) + 1e-12)))


def export_onnx(module, args, path, input_names, output_names, opset=17):
    import torch

    module.eval()
    with torch.no_grad():
        torch.onnx.export(
            module, args, str(path), input_names=input_names,
            output_names=output_names, opset_version=opset,
            do_constant_folding=True, dynamo=False,
        )
    print(f"  exported {Path(path).name} {os.path.getsize(path) / 1e6:.1f} MB", flush=True)


def ort_session(path, threads=8):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts,
                                providers=["CPUExecutionProvider"])

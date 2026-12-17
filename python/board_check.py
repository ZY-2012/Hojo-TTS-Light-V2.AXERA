#!/usr/bin/env python3
"""AX650 per-graph accuracy check: axmodel vs FP32 ONNX reference I/O.

    python3 python/board_check.py [--models models] [--eval export/eval_io]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hojo_ax.tts import AxEngine  # noqa: E402


def metrics(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    snr = float(10 * np.log10(np.sum(a * a) / (np.sum((a - b) ** 2) + 1e-12)))
    mae = float(np.mean(np.abs(a - b)))
    mx = float(np.max(np.abs(a - b)))
    return cos, snr, mae, mx


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=os.path.join(here, "models"))
    ap.add_argument("--eval", default=os.path.join(here, "export", "eval_io"))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if not os.path.isdir(a.eval):
        # board may not mount export/eval_io separately; allow eval_io inside models/../eval_io
        print("eval dir missing:", a.eval)
        return 1
    graphs = sorted(d for d in os.listdir(a.eval)
                    if os.path.isdir(os.path.join(a.eval, d)))
    report = {}
    for name in graphs:
        path = os.path.join(a.models, name + ".axmodel")
        if not os.path.exists(path):
            path = os.path.join(a.models, "models", name + ".axmodel")
        if not os.path.exists(path):
            for cand in (os.path.join(a.models, name + ".onnx"),):
                if os.path.exists(cand):
                    path = cand
        if not os.path.exists(path):
            print(f"== {name}: missing, skip")
            continue
        engine = AxEngine(path)
        folder = os.path.join(a.eval, name)
        ins = {}
        for f in sorted(os.listdir(folder)):
            if f.startswith("in_") and f.endswith(".npy"):
                ins[f[3:-4]] = np.load(os.path.join(folder, f))
        outs = {}
        for f in sorted(os.listdir(folder)):
            if f.startswith("out_") and f.endswith(".npy"):
                arr = np.load(os.path.join(folder, f), allow_pickle=True)
                outs[f[4:-4]] = arr
        n = len(next(iter(ins.values())))
        print(f"== {name} ({n} samples)")
        name_rows = []
        for i in range(n):
            feed = {k: np.ascontiguousarray(v[i], np.float32) for k, v in ins.items()
                    if k in engine.input_names}
            got_all = engine.run(feed)
            for out_name, got in zip(engine.output_names, got_all):
                if out_name not in outs:
                    continue
                ref = outs[out_name][i]
                got = np.asarray(got).reshape(np.shape(ref))
                if np.issubdtype(ref.dtype, np.integer):
                    same = float(np.mean(np.round(got) == ref))
                    print(f"  s{i} {out_name:14s} int-match {same * 100:.3f}%")
                    name_rows.append({"sample": i, "output": out_name, "int_match": same})
                else:
                    cos, snr, mae, mx = metrics(ref, got)
                    print(f"  s{i} {out_name:14s} cosine {cos:.6f}  SNR {snr:6.2f} dB  max {mx:.4g}")
                    key = f"s{i}:{out_name}"
                    name_rows.append({"sample": i, "output": out_name, "cosine": cos,
                                      "snr": snr, "mae": mae, "max_abs_diff": mx})
        report[name] = name_rows
    cos_vals = [r["cosine"] for rows in report.values() for r in rows if "cosine" in r]
    if cos_vals:
        print(f"\nchecked {len(cos_vals)} float tensors: min cos {min(cos_vals):.6f}, "
              f"mean cos {np.mean(cos_vals):.6f}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(report, f, indent=2)
        print("saved", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

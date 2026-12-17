#!/usr/bin/env python3
"""Hojo-TTS-Light-V2 (AX650) command line demo.

    python3 python/demo.py --model-dir models --assets models/assets \
        --text "你好，欢迎使用语音合成模型。" \
        --reference samples/reference_zh.wav --output out.wav
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hojo_ax import HojoAX, write_wav  # noqa: E402
from hojo_ax import audio as A  # noqa: E402


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.environ.get("HOJO_MODEL_DIR",
                                                         os.path.join(here, "models")))
    ap.add_argument("--assets", default=os.environ.get("HOJO_ASSETS",
                                                       os.path.join(here, "models", "assets")))
    ap.add_argument("--engine", default="ax", choices=["ax", "onnx"])
    ap.add_argument("--text", default="你好，欢迎使用语音合成模型。")
    ap.add_argument("--reference", default=os.path.join(here, "samples", "reference_zh.wav"))
    ap.add_argument("--output", default="out.wav")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-new-frames", type=int, default=0)
    ap.add_argument("--stop-threshold", type=float, default=0.3)
    ap.add_argument("--ref-max-seconds", type=float, default=4.8)
    ap.add_argument("--diffusion-steps", type=int, default=4, choices=(1, 4))
    ap.add_argument("--no-normalize-ref", dest="normalize_ref", action="store_false",
                    default=True)
    ap.add_argument("--repeat", type=int, default=1, help="repeat runs (warm reference cache)")
    ap.add_argument("--split", action="store_true", help="split long text by sentences")
    a = ap.parse_args()
    tts = HojoAX(a.model_dir, a.assets, engine=a.engine)
    max_frames = a.max_new_frames if a.max_new_frames > 0 else None
    texts = tts.split_text(a.text) if a.split else [a.text]
    outs = []
    for _ in range(max(1, a.repeat) - 1):
        for t in texts:
            for _ in tts.synthesize_stream(t, a.reference, seed=a.seed,
                                           max_new_frames=2, stop_threshold=a.stop_threshold,
                                           ref_max_seconds=a.ref_max_seconds,
                                           diffusion_steps=a.diffusion_steps,
                                           normalize_ref=a.normalize_ref):
                pass
    started = time.perf_counter()
    for t in texts:
        wav = tts.synthesize(t, a.reference, seed=a.seed, max_new_frames=max_frames,
                             stop_threshold=a.stop_threshold,
                             ref_max_seconds=a.ref_max_seconds,
                             diffusion_steps=a.diffusion_steps,
                             normalize_ref=a.normalize_ref)
        outs.append(wav)
        print(json.dumps(tts.last_timing, indent=2, ensure_ascii=False), flush=True)
    wav = np.concatenate(outs) if len(outs) > 1 else outs[0]
    A.write_wav(a.output, wav, tts.sr)
    print(f"wall {time.perf_counter() - started:.3f}s, audio {len(wav) / tts.sr:.2f}s, "
          f"saved {a.output}")


if __name__ == "__main__":
    main()

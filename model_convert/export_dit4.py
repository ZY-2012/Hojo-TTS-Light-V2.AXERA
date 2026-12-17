#!/usr/bin/env python3
"""Export the 4-step distilled AudioDiT frame graph (same weights as 1-step)."""
from __future__ import annotations

import numpy as np
import torch

import common as C

C.setup_paths()


def main():
    from cpu.sessions.wrappers import DitFrame, replace_rms_norm_for_onnx

    model = C.load_model()
    head = model.audio_diffusion_head
    replace_rms_norm_for_onnx(head)
    mod = DitFrame(head, 4)
    g = torch.Generator().manual_seed(123)
    noise = torch.randn(1, 64, generator=g)
    hidden = torch.randn(1, 1024, generator=g)
    previous = torch.randn(1, 64, generator=g)
    times = torch.randn(4, 1024, generator=g) * 0.1
    delta = torch.randn(1, 1024, generator=g) * 0.1
    strength = torch.randn(1, 1024, generator=g) * 0.1
    step_condition = torch.randn(1, 1024, generator=g) * 0.1
    modulation = torch.randn(4, 1, 6144, generator=g) * 0.01
    args = (noise, hidden, previous, times, delta, strength, step_condition, modulation)
    with torch.no_grad():
        out = mod(*args)
    names_in = ["noise", "hidden", "previous", "times", "delta", "strength",
                "step_condition", "modulation"]
    C.export_onnx(mod, args, C.ONNX_DIR / "hojo_dit_frame_cached_4.onnx",
                  names_in, ["scaled_latent"])
    sess = C.ort_session(C.ONNX_DIR / "hojo_dit_frame_cached_4.onnx")
    feed = {k: v.numpy() for k, v in zip(names_in, args)}
    got = sess.run(None, feed)[0]
    print("  dit4 cos vs torch", C.cosine(out.numpy(), got))
    assert C.cosine(out.numpy(), got) > 0.99999


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build calibration + eval_io for the 4-step DiT frame graph.

Reuses the real noise/hidden/previous/modulation samples recorded for the 1-step
DiT, and pairs them with the 4-step static conditions (times/delta/strength/
step_condition) from export/assets.
"""
from __future__ import annotations

import shutil
import numpy as np

import common as C

ASSET = C.ASSET_DIR
SRC = C.CALIB_DIR / "hojo_dit_frame_cached_1"
DST = C.CALIB_DIR / "hojo_dit_frame_cached_4"
ONNX = C.ONNX_DIR / "hojo_dit_frame_cached_4.onnx"


def main():
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    cond = {
        "times": np.load(ASSET / "dit_times_4.npy").astype(np.float32),
        "delta": np.load(ASSET / "dit_delta_4.npy").astype(np.float32),
        "strength": np.load(ASSET / "dit_strength_4.npy").astype(np.float32),
        "step_condition": np.load(ASSET / "dit_step_condition_4.npy").astype(np.float32),
    }
    copy_tensors = ("noise", "hidden", "previous", "modulation")
    tags = sorted(p.name for p in (SRC / "noise").glob("*.npy"))
    for tensor in copy_tensors:
        d = DST / tensor
        d.mkdir(parents=True, exist_ok=True)
        for tag in tags:
            shutil.copy2(SRC / tensor / tag, d / tag)
    for tensor, arr in cond.items():
        d = DST / tensor
        d.mkdir(parents=True, exist_ok=True)
        for tag in tags:
            np.save(d / tag, arr)
    print("dit4 calib samples:", len(tags), "tensors:", sorted(p.name for p in DST.iterdir()))

    # eval_io from first 2 real samples
    ev_src = C.EVAL_DIR / "hojo_dit_frame_cached_1"
    ev_dst = C.EVAL_DIR / "hojo_dit_frame_cached_4"
    if ev_dst.exists():
        shutil.rmtree(ev_dst)
    ev_dst.mkdir(parents=True)
    sess = C.ort_session(ONNX)
    feeds = []
    for i in range(2):
        feed = {}
        for k in ("noise", "hidden", "previous", "modulation"):
            feed[k] = np.load(ev_src / f"in_{k}.npy")[i].astype(np.float32)
        for k, arr in cond.items():
            feed[k] = arr.astype(np.float32)
        feeds.append(feed)
    outs = [sess.run(None, feed) for feed in feeds]
    for k in sess.get_inputs():
        np.save(ev_dst / f"in_{k.name}.npy",
                np.stack([f[k.name] for f in feeds]).astype(np.float32))
    for oi, o in enumerate(sess.get_outputs()):
        np.save(ev_dst / f"out_{o.name}.npy",
                np.stack([run[oi] for run in outs]).astype(np.float32))
    print("dit4 eval_io written to", ev_dst)


if __name__ == "__main__":
    main()

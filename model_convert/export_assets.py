#!/usr/bin/env python3
"""Export host-side tables / constants for the Hojo-TTS-Light-V2 AX650 runtime."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

import common as C


def f32(t):
    return np.ascontiguousarray(t.detach().float().cpu().numpy(), dtype=np.float32)


def main():
    import torch
    from safetensors.torch import load_file

    out = C.ASSET_DIR
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("tokenizer",):
        (out / sub).mkdir(parents=True, exist_ok=True)

    # ---- tokenizer files ----
    for name in ("tokenizer.model", "tokenizer_config.json", "added_tokens.json",
                 "special_tokens_map.json"):
        src = C.HF_DIR / "tokenizer" / name
        if src.is_file():
            shutil.copy2(src, out / "tokenizer" / name)

    # ---- LLM tensors ----
    llm = load_file(str(C.HF_DIR / "cuda" / "llm" / "model.safetensors"))
    emb = llm["qwen_backbone.embed_tokens.weight"].float().cpu().numpy()
    np.save(out / "embed_tokens.npy", np.ascontiguousarray(emb, np.float32))
    # runtime embeds = speaker @ W.T with W [1024,256]
    np.save(out / "lm_speaker_linear_w.npy", f32(llm["lm_speaker_linear.weight"]))
    np.save(out / "stop_w.npy", f32(llm["stop_predictor.weight"]))
    np.save(out / "stop_b.npy", f32(llm["stop_predictor.bias"]))

    adapters = load_file(str(C.HF_DIR / "cuda" / "llm" / "online_adapters.safetensors"))
    np.save(out / "vae_to_lm_w.npy", f32(adapters["vae_to_lm.weight"]))
    np.save(out / "vae_input_norm_w.npy", f32(adapters["vae_input_norm.weight"]))
    np.save(out / "vae_input_norm_b.npy", f32(adapters["vae_input_norm.bias"]))

    # ---- speaker encoder head tensors ----
    spk = load_file(str(C.HF_DIR / "cuda" / "speaker_encoder" / "model.safetensors"))
    for key, name in (
        ("bn.running_mean", "spk_bn_mean.npy"),
        ("bn.running_var", "spk_bn_var.npy"),
        ("bn.weight", "spk_bn_w.npy"),
        ("bn.bias", "spk_bn_b.npy"),
        ("linear.weight", "spk_linear_w.npy"),
        ("linear.bias", "spk_linear_b.npy"),
    ):
        np.save(out / name, f32(spk[key]))

    # mel filter + window are deterministic buffers of LogMelSpectrogram
    spk_model = C.load_speaker()
    np.save(out / "mel_filter.npy", f32(spk_model.feature_extract.mel_filter))
    np.save(out / "mel_window.npy", f32(spk_model.feature_extract.window))

    # ---- DiT static conditions + speaker adaLN weights ----
    model = C.load_model()
    head = model.audio_diffusion_head
    from utils.dit_sampler import CachedEuler

    dummy_spk = torch.zeros(1, 256, dtype=torch.float32)
    cached = CachedEuler(head, 1, 0.0, 0.0, dummy_spk, False, guidance=2.0)
    times = cached.times[0]
    if times.dim() == 3:
        times = times[:, 0, :]
    delta = cached.delta
    strength = cached.strength
    step_condition = cached.step_condition
    np.save(out / "dit_times.npy", f32(times).reshape(1, 1024))
    np.save(out / "dit_delta.npy", f32(delta).reshape(1, 1024))
    np.save(out / "dit_strength.npy", f32(strength).reshape(1, 1024))
    np.save(out / "dit_step_condition.npy", f32(step_condition).reshape(1, 1024))
    # 4-step Euler sampler static conditions (same weights; dt = 0.25)
    cached4 = CachedEuler(head, 4, 0.0, 0.0, dummy_spk, False, guidance=2.0)
    times4 = torch.stack([t.reshape(1024) for t in cached4.times], dim=0)
    np.save(out / "dit_times_4.npy", f32(times4).reshape(4, 1024))
    np.save(out / "dit_delta_4.npy", f32(cached4.delta).reshape(1, 1024))
    np.save(out / "dit_strength_4.npy", f32(cached4.strength).reshape(1, 1024))
    np.save(out / "dit_step_condition_4.npy", f32(cached4.step_condition).reshape(1, 1024))

    adaln_w = np.stack([
        f32(layer.speaker_adaln.weight) for layer in head.decoder.layers
    ], axis=0)  # [4, 6144, 256]
    np.save(out / "dit_adaln_w.npy", adaln_w)
    assert all(layer.speaker_adaln.bias is None for layer in head.decoder.layers)

    np.save(out / "qwen_inv_freq.npy",
            f32(model.lm.model.rotary_emb.inv_freq).reshape(-1))
    rope_scaling = float(model.lm.model.rotary_emb.attention_scaling)

    stats = json.loads((C.HF_DIR / "cuda" / "audio_vae" / "latent_stats.json").read_text())
    cfg = {
        "model": "Hojo-TTS-Light-V2",
        "variant": "guidance_step",
        "sample_rate": C.SR,
        "hop_length": C.VAE_HOP,
        "latent_dim": C.LATENT_DIM,
        "lm_hidden": C.LM_HIDDEN,
        "lm_layers": C.LM_LAYERS,
        "lm_kv_heads": C.LM_KV_HEADS,
        "lm_head_dim": C.LM_HEAD_DIM,
        "speech_scaling_factor": float(stats["speech_scaling_factor"]),
        "speech_bias_factor": float(stats["speech_bias_factor"]),
        "diffusion_steps": 4,
        "diffusion_steps_supported": [1, 4],
        "qwen_rope_scaling": rope_scaling,
        "guidance": 2.0,
        "ref_samples": C.REF_SAMPLES,
        "ref_frames": C.REF_FRAMES,
        "speaker_mel_frames": C.SPK_FRAMES,
        "prefill_buckets": list(C.PREFILL_BUCKETS),
        "decode_capacities": list(C.DECODE_CAPACITIES),
        "mel": {
            "sample_rate": C.SPK_SR, "n_fft": 512, "hop": 160,
            "win_length": 400, "n_mels": 80, "eps": 1e-6,
        },
        "prompt": {
            "prefix": (
                "Transform the text into speech output, utilizing the distinct voice "
                "of the provided speech sample.\nvoice reference:\n<|im_start|>"
            ),
            "after_speaker": "<|im_end|>\n<|im_start|>",
            "tail_fmt": "<|im_end|>\ntext input:\n{text}\n<|endofprompt|>",
        },
        "vocab_size": int(emb.shape[0]),
    }
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2))
    print("assets written to", out)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Export static-shape ONNX graphs for Hojo-TTS-Light-V2 on AX650.

Exports:
  audio_vae_encode.onnx          wav [1,1,115200] -> latent [1,60,64]
  audio_vae_decode_chunk.onnx    latent [1,1,64] + 18 states -> pcm [1,1920] + 18 states
  spk_body.onnx                  logmel [1,80,801] + mask [1,1,801] -> stats [1,6912]
  hojo_qwen_prefill_256/512.onnx embeds [1,TP,1024] -> hidden [1,TP,1024], k/v x7
  hojo_qwen_decode_256/512.onnx  latent [1,64], position, past k/v -> hidden + new k/v x7
  hojo_dit_frame_cached_1.onnx   copied from upstream HF package

Run:  python model_convert/export_onnx.py [--only name,...]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import common as C

C.setup_paths()
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb  # noqa: E402


def remove_weight_norm_all(root):
    n = 0
    for m in root.modules():
        if hasattr(m, "weight_g"):
            torch.nn.utils.remove_weight_norm(m)
            n += 1
    return n


def stuff_dilated_depthwise(root):
    """Rewrite depthwise dilated convs as dilation-1 zero-stuffed kernels."""
    n = 0
    for m in root.modules():
        if not isinstance(m, nn.Conv1d) or m.groups == 1:
            continue
        d = int(m.dilation[0])
        if d <= 1:
            continue
        w = m.weight.detach()
        k = w.shape[-1]
        w2 = torch.zeros(w.shape[0], w.shape[1], (k - 1) * d + 1, dtype=w.dtype)
        w2[:, :, ::d] = w
        m.weight = nn.Parameter(w2)
        m.dilation = (1,)
        n += 1
    return n


class VAEEncoder(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, wav):
        mu = self.encoder(wav, include_logvar=False)["mu"]  # [1,64,F]
        return mu.transpose(1, 2).contiguous()


class SpeakerBodyMasked(nn.Module):
    """ECAPA trunk + attentive stats pool, exact for variable valid length."""

    def __init__(self, spk):
        super().__init__()
        self.spk = spk

    def forward(self, logmel, mask):
        s = self.spk
        valid = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        eps = float(s.instance_norm.eps)
        mean = (logmel * mask).sum(-1, keepdim=True) / valid
        var = (((logmel - mean) ** 2) * mask).sum(-1, keepdim=True) / valid
        x = (logmel - mean) / torch.sqrt(var + eps) * mask

        def bn(mod, t):
            return F.batch_norm(
                t, mod.running_mean, mod.running_var, mod.weight, mod.bias,
                False, mod.momentum, mod.eps,
            )

        def conv_bn(conv, bnmod, t):
            y = F.conv1d(t, conv.weight, conv.bias, conv.stride, conv.padding,
                         conv.dilation, conv.groups)
            return bn(bnmod, F.relu(y)) * mask

        def res2(mod, t):
            splits = torch.split(t, mod.width, dim=1)
            outs = []
            chunk = None
            for idx in range(mod.nums):
                chunk = splits[idx] if idx == 0 else chunk + splits[idx]
                c = mod.convs[idx]
                y = F.conv1d(chunk, c.weight, c.bias, c.stride, c.padding,
                             c.dilation, c.groups)
                y = bn(mod.bns[idx], F.relu(y)) * mask
                chunk = y
                outs.append(y)
            if mod.scale != 1:
                outs.append(splits[mod.nums])
            return torch.cat(outs, dim=1)

        def se(mod, t):
            out = (t * mask).sum(-1, keepdim=True) / valid  # [1,C,1]
            out = F.relu(mod.linear1(out.transpose(1, 2)))  # [1,1,bottleneck]
            out = torch.sigmoid(mod.linear2(out)).transpose(1, 2)  # [1,C,1]
            return t * out

        def seres(mod, t):
            residual = t if mod.shortcut is None else (
                F.conv1d(t, mod.shortcut.weight, mod.shortcut.bias) * mask)
            y = conv_bn(mod.conv1.conv, mod.conv1.bn, t)
            y = res2(mod.res2, y)
            y = conv_bn(mod.conv2.conv, mod.conv2.bn, y)
            y = se(mod.se, y)
            return (y + residual) * mask

        out1 = conv_bn(s.layer1.conv, s.layer1.bn, x)
        out2 = seres(s.layer2, out1)
        out3 = seres(s.layer3, out2)
        out4 = seres(s.layer4, out3)
        out = torch.cat([out2, out3, out4], dim=1)
        out = F.relu(F.conv1d(out, s.conv.weight, s.conv.bias)) * mask

        p = s.pooling
        cm = ((out * mask).sum(-1, keepdim=True) / valid).expand_as(out)
        var2 = (((out - cm) ** 2) * mask).sum(-1, keepdim=True) / (valid - 1).clamp_min(1.0)
        cs = torch.sqrt(var2 + 1e-10).expand_as(out)
        alpha = torch.tanh(F.conv1d(torch.cat((out, cm, cs), dim=1),
                                    p.linear1.weight, p.linear1.bias))
        logits = F.conv1d(alpha, p.linear2.weight, p.linear2.bias)
        logits = logits + (1.0 - mask) * (-1e9)
        alpha = torch.softmax(logits, dim=2)
        bucket_mean = torch.sum(alpha * out, dim=2)
        resid = torch.sum(alpha * (out ** 2), dim=2) - bucket_mean ** 2
        std = torch.sqrt(resid.clamp(min=1e-9))
        return torch.cat([bucket_mean, std], dim=1)


class QwenPrefillStatic(nn.Module):
    """Full-prefix Qwen3 forward with fixed TP tokens, returning all hidden + KV."""

    def __init__(self, backbone, tp):
        super().__init__()
        cfg = backbone.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.num_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // self.num_heads))
        self.repeat = self.num_heads // self.num_kv_heads
        self.tp = int(tp)
        self.layers = nn.ModuleList(backbone.layers[: self.num_layers])
        self.norm = backbone.norm
        self.rotary_emb = backbone.rotary_emb
        self.scaling = float(self.layers[0].self_attn.scaling)
        causal = (torch.tril(torch.ones(self.tp, self.tp, dtype=torch.float32)) - 1.0) * 1e4
        self.register_buffer("mask_add", causal.view(1, 1, self.tp, self.tp))

    def forward(self, inputs_embeds):
        bsz = 1
        seq = self.tp
        position_ids = torch.arange(seq, dtype=torch.long).view(1, -1)
        cos, sin = self.rotary_emb(inputs_embeds, position_ids)
        hidden = inputs_embeds
        outputs = []
        for layer in self.layers:
            residual = hidden
            x = layer.input_layernorm(hidden)
            attn = layer.self_attn
            shape = (bsz, seq, -1, self.head_dim)
            q = attn.q_norm(attn.q_proj(x).view(shape)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(x).view(shape)).transpose(1, 2)
            v = attn.v_proj(x).view(shape).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            outputs.extend((k, v))
            if self.repeat != 1:
                k_full = k.repeat_interleave(self.repeat, dim=1)
                v_full = v.repeat_interleave(self.repeat, dim=1)
            else:
                k_full, v_full = k, v
            scores = torch.matmul(q, k_full.transpose(2, 3)) * self.scaling
            scores = scores + self.mask_add
            probs = torch.softmax(scores, dim=-1)
            attn_out = torch.matmul(probs, v_full)
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq, -1)
            hidden = residual + attn.o_proj(attn_out)
            residual = hidden
            hidden = residual + layer.mlp(layer.post_attention_layernorm(hidden))
        hidden = self.norm(hidden)
        return (hidden, *outputs)


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class QwenDecodeMasked(nn.Module):
    """One Qwen3 decode step with float mask/rope inputs; returns new k/v only."""

    def __init__(self, model, capacity):
        super().__init__()
        backbone = model.lm.model
        cfg = backbone.config
        self.capacity = int(capacity)
        self.num_layers = int(cfg.num_hidden_layers)
        self.num_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // self.num_heads))
        self.repeat = self.num_heads // self.num_kv_heads
        self.layers = nn.ModuleList(backbone.layers[: self.num_layers])
        self.norm = backbone.norm
        self.scaling = float(self.layers[0].self_attn.scaling)

    def forward(self, embed, mask_add, cos, sin, *past_kv):
        hidden = embed  # [1,1,1024]
        outputs = []
        for i, layer in enumerate(self.layers):
            past_k = past_kv[2 * i]
            past_v = past_kv[2 * i + 1]
            residual = hidden
            x = layer.input_layernorm(hidden)
            attn = layer.self_attn
            bsz, seq_len, _ = x.shape
            shape = (bsz, seq_len, -1, self.head_dim)
            q = attn.q_norm(attn.q_proj(x).view(shape)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(x).view(shape)).transpose(1, 2)
            v = attn.v_proj(x).view(shape).transpose(1, 2)
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
            outputs.extend((k, v))
            k_all = torch.cat([past_k, k], dim=2)
            v_all = torch.cat([past_v, v], dim=2)
            if self.repeat != 1:
                k_full = k_all.repeat_interleave(self.repeat, dim=1)
                v_full = v_all.repeat_interleave(self.repeat, dim=1)
            else:
                k_full, v_full = k_all, v_all
            scores = torch.matmul(q, k_full.transpose(2, 3)) * self.scaling
            scores = scores + mask_add
            probs = torch.softmax(scores, dim=-1)
            attn_out = torch.matmul(probs, v_full)
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
            hidden = residual + attn.o_proj(attn_out)
            residual = hidden
            hidden = residual + layer.mlp(layer.post_attention_layernorm(hidden))
        hidden = self.norm(hidden)[:, 0, :]
        return (hidden, *outputs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    only = set(a.only.split(",")) if a.only else None
    C.ONNX_DIR.mkdir(parents=True, exist_ok=True)

    def want(name):
        return only is None or name in only

    torch.set_grad_enabled(False)

    # ---------------- DiT (copy upstream static graph) ----------------
    if want("dit"):
        src = C.HF_DIR / "onnx" / "hojo_dit_frame_cached_1.onnx"
        shutil.copy2(src, C.ONNX_DIR / "hojo_dit_frame_cached_1.onnx")
        print("copied", C.ONNX_DIR / "hojo_dit_frame_cached_1.onnx")

    # ---------------- VAE encoder + decoder ----------------
    if want("vae") or want("vae_enc") or want("vae_dec"):
        vae = C.load_vae()
        wav = torch.randn(1, 1, C.REF_SAMPLES, generator=torch.Generator().manual_seed(1))
        lat_in = torch.randn(1, C.LATENT_DIM, C.REF_FRAMES,
                             generator=torch.Generator().manual_seed(2))
        with torch.no_grad():
            ref_mu = vae.encoder(wav, include_logvar=False)["mu"]
            ref_dec = vae.decoder(lat_in)
        print("VAE weight_norm removed:", remove_weight_norm_all(vae.encoder),
              remove_weight_norm_all(vae.decoder))
        print("VAE depthwise dilated stuffed:", stuff_dilated_depthwise(vae.encoder),
              stuff_dilated_depthwise(vae.decoder))
        with torch.no_grad():
            got_mu = vae.encoder(wav, include_logvar=False)["mu"]
            got_dec = vae.decoder(lat_in)
        print("  stuffed vs original enc cos", C.cosine(ref_mu.numpy(), got_mu.numpy()),
              "dec cos", C.cosine(ref_dec.numpy(), got_dec.numpy()))
        assert C.cosine(ref_mu.numpy(), got_mu.numpy()) > 0.999999
        assert C.cosine(ref_dec.numpy(), got_dec.numpy()) > 0.999999

        if want("vae") or want("vae_enc"):
            print("== export audio_vae_encode")
            enc = VAEEncoder(vae.encoder)
            x = torch.zeros(1, 1, C.REF_SAMPLES)
            y = enc(x)
            assert tuple(y.shape) == (1, C.REF_FRAMES, C.LATENT_DIM), y.shape
            C.export_onnx(enc, (x,), C.ONNX_DIR / "audio_vae_encode.onnx",
                          ["wav"], ["latent"])
            mex = C.ort_session(C.ONNX_DIR / "audio_vae_encode.onnx")
            xr = torch.randn(1, 1, C.REF_SAMPLES, generator=torch.Generator().manual_seed(3))
            with torch.no_grad():
                ref = enc(xr).numpy()
            got = mex.run(None, {"wav": xr.numpy()})[0]
            print("  vae_enc cos", C.cosine(ref, got))
            assert C.cosine(ref, got) > 0.999999

        if want("vae") or want("vae_dec"):
            print("== export audio_vae_decode_chunk")
            from cpu.sessions.wrappers import ExplicitVAEDecodeChunk

            class StaticChunk(ExplicitVAEDecodeChunk):
                def forward(self, latent, *states):
                    out = super().forward(latent, *states)
                    pcm = out[0].reshape(1, 1920)
                    return (pcm, *out[1:])

            dec = StaticChunk(vae.decoder)
            states = dec.zero_states()
            lat = torch.zeros(1, 1, 64)
            with torch.no_grad():
                outs = dec(lat, *states)
            names_in = ["latent"] + [f"state_in_{i}" for i in range(len(states))]
            names_out = ["pcm"] + [f"state_out_{i}" for i in range(len(states))]
            C.export_onnx(dec, (lat, *states), C.ONNX_DIR / "audio_vae_decode_chunk.onnx",
                          names_in, names_out)
            meta = {
                "num_states": len(dec.specs),
                "state_shapes": [[1, s.channels, s.length] for s in dec.specs],
                "pcm_shape": [1, 1920],
                "specs": [
                    {"kind": s.kind, "channels": s.channels, "length": s.length,
                     "trim": s.trim, "stride": s.stride} for s in dec.specs
                ],
            }
            (C.ONNX_DIR / "audio_vae_decode_chunk.json").write_text(
                json.dumps(meta, indent=2))
            # validate streaming chunk decode vs full torch decode
            mdec = C.ort_session(C.ONNX_DIR / "audio_vae_decode_chunk.onnx")
            n = 20
            zvae = torch.randn(1, C.LATENT_DIM, n,
                               generator=torch.Generator().manual_seed(4)) * 0.5
            with torch.no_grad():
                ref_full = vae.decoder(zvae)[0, 0].numpy()
            states_np = [np.zeros(sh, np.float32) for sh in meta["state_shapes"]]
            chunks = []
            for t in range(n):
                feed = {"latent": zvae[:, :, t:t + 1].transpose(1, 2).contiguous().numpy().astype(np.float32)}
                for i, st in enumerate(states_np):
                    feed[f"state_in_{i}"] = st
                out = mdec.run(None, feed)
                chunks.append(out[0].reshape(-1))
                states_np = [np.asarray(o, np.float32) for o in out[1:]]
            got_full = np.concatenate(chunks)
            m = min(len(ref_full), len(got_full))
            print("  vae_dec chunk vs full cos", C.cosine(ref_full[:m], got_full[:m]),
                  "max", np.max(np.abs(ref_full[:m] - got_full[:m])))
            assert C.cosine(ref_full[:m], got_full[:m]) > 0.9999
        del vae

    # ---------------- speaker body ----------------
    if want("spk"):
        print("== export spk_body")
        spk = C.load_speaker()
        body = SpeakerBodyMasked(spk)
        torch.manual_seed(5)
        wav16 = torch.randn(1, int(4.32 * 16000))
        with torch.no_grad():
            mel = spk.feature_extract(wav16)[0][None]
        # exact reference trunk
        with torch.no_grad():
            x = spk.instance_norm(mel)
            o1 = spk.layer1(x)
            o2 = spk.layer2(o1)
            o3 = spk.layer3(o2)
            o4 = spk.layer4(o3)
            out = F.relu(spk.conv(torch.cat([o2, o3, o4], 1)))
            stats_ref = spk.pooling(out)

        L = mel.shape[-1]
        lp = torch.zeros(1, 80, C.SPK_FRAMES)
        lp[:, :, :L] = mel
        mask = torch.zeros(1, 1, C.SPK_FRAMES)
        mask[:, :, :L] = 1.0
        with torch.no_grad():
            stats_got = body(lp, mask)
        print("  spk body cos", C.cosine(stats_ref.numpy(), stats_got.numpy()))
        assert C.cosine(stats_ref.numpy(), stats_got.numpy()) > 0.999999
        C.export_onnx(body, (lp, mask), C.ONNX_DIR / "spk_body.onnx",
                      ["logmel", "mask"], ["stats"])
        ms = C.ort_session(C.ONNX_DIR / "spk_body.onnx")
        got_onnx = ms.run(None, {"logmel": lp.numpy(), "mask": mask.numpy()})[0]
        print("  spk onnx cos", C.cosine(stats_ref.numpy(), got_onnx))
        assert C.cosine(stats_ref.numpy(), got_onnx) > 0.99999
        del spk, body

    # ---------------- Qwen prefill / decode ----------------
    if want("lm") or want("prefill") or want("decode"):
        print("== load model for LM/DiT")
        model = C.load_model()
        from cpu.sessions.wrappers import replace_rms_norm_for_onnx

        n_patch = replace_rms_norm_for_onnx(model.lm.model)
        print("  patched RMSNorm:", n_patch)
        backbone = model.lm.model

        if want("lm") or want("prefill"):
            for tp in C.PREFILL_BUCKETS:
                print(f"== export hojo_qwen_prefill_{tp}")
                pre = QwenPrefillStatic(backbone, tp)
                e = torch.randn(1, tp, C.LM_HIDDEN, generator=torch.Generator().manual_seed(6 + tp))
                with torch.no_grad():
                    outs = pre(e)
                names_out = ["hidden"] + [
                    x for i in range(C.LM_LAYERS) for x in (f"k{i}", f"v{i}")]
                C.export_onnx(pre, (e,), C.ONNX_DIR / f"hojo_qwen_prefill_{tp}.onnx",
                              ["inputs_embeds"], names_out)
                ms = C.ort_session(C.ONNX_DIR / f"hojo_qwen_prefill_{tp}.onnx")
                got = ms.run(None, {"inputs_embeds": e.numpy()})
                worst = min(C.cosine(o.numpy(), g) for o, g in zip(outs, got))
                print(f"  prefill_{tp} min cos vs torch {worst:.7f}")
                assert worst > 0.99999
                # validate vs upstream dynamic prefill ONNX if present
                dyn_path = C.HF_DIR / "onnx" / "hojo_qwen_prefill.onnx"
                if dyn_path.is_file():
                    mdyn = C.ort_session(dyn_path)
                    ref = mdyn.run(None, {"inputs_embeds": e.contiguous().numpy()})
                    got = ms.run(None, {"inputs_embeds": e.contiguous().numpy()})
                    hc = C.cosine(ref[0], got[0][0, tp - 1])
                    kvc = min(C.cosine(ref[1 + i], got[1 + i]) for i in range(len(ref) - 1))
                    print("  vs upstream dynamic prefill hidden cos", hc, "kv cos", kvc)
                    assert hc > 0.9999 and kvc > 0.9999
                del pre

        if want("lm") or want("decode"):
            for cap in C.DECODE_CAPACITIES:
                print(f"== export hojo_qwen_decode_{cap}")
                dec = QwenDecodeMasked(model, cap)
                embed = torch.randn(1, 1, C.LM_HIDDEN,
                                    generator=torch.Generator().manual_seed(20 + cap))
                pos_val = 37
                mask = torch.full((1, 1, 1, cap + 1), -30.0)
                mask[..., :pos_val] = 0.0
                mask[..., cap] = 0.0
                cos = torch.zeros(1, 1, 1, 128)
                sin = torch.zeros(1, 1, 1, 128)
                inv_freq = model.lm.model.rotary_emb.inv_freq.float()
                freqs = (torch.tensor([float(pos_val)])[:, None] * inv_freq[None, :])
                emb_rope = torch.cat([freqs, freqs], dim=-1)
                cos[0, 0, 0] = torch.cos(emb_rope)[0]
                sin[0, 0, 0] = torch.sin(emb_rope)[0]
                past = [
                    torch.randn(1, C.LM_KV_HEADS, cap, C.LM_HEAD_DIM,
                                generator=torch.Generator().manual_seed(100 + i)) * 0.1
                    for i in range(2 * C.LM_LAYERS)
                ]
                with torch.no_grad():
                    outs = dec(embed, mask, cos, sin, *past)
                names_in = ["embed", "mask_add", "cos", "sin"] + [
                    x for i in range(C.LM_LAYERS) for x in (f"past_k_{i}", f"past_v_{i}")]
                names_out = ["hidden"] + [
                    x for i in range(C.LM_LAYERS) for x in (f"new_k_{i}", f"new_v_{i}")]
                C.export_onnx(dec, (embed, mask, cos, sin, *past),
                              C.ONNX_DIR / f"hojo_qwen_decode_{cap}.onnx",
                              names_in, names_out)
                ms = C.ort_session(C.ONNX_DIR / f"hojo_qwen_decode_{cap}.onnx")
                feed = {"embed": embed.numpy(), "mask_add": mask.numpy(),
                        "cos": cos.numpy(), "sin": sin.numpy()}
                for i in range(C.LM_LAYERS):
                    feed[f"past_k_{i}"] = past[2 * i].numpy()
                    feed[f"past_v_{i}"] = past[2 * i + 1].numpy()
                got = ms.run(None, feed)
                worst = min(C.cosine(o.numpy(), g) for o, g in zip(outs, got))
                print(f"  decode_{cap} min cos vs torch {worst:.7f}")
                assert worst > 0.99999
                # validate against upstream decode (latent -> hidden) for same past
                up = C.HF_DIR / "onnx" / f"hojo_qwen_decode_{cap}.onnx"
                if up.is_file():
                    latent = torch.randn(1, 64, generator=torch.Generator().manual_seed(77))
                    with torch.no_grad():
                        lat_embed = model.vae_input_norm(model.vae_to_lm(latent)).unsqueeze(1)
                    feed2 = dict(feed)
                    feed2["embed"] = lat_embed.numpy()
                    got2 = ms.run(None, feed2)
                    up_feed = {"latent": latent.numpy(),
                               "position": np.asarray([pos_val], dtype=np.int64)}
                    for i in range(C.LM_LAYERS):
                        up_feed[f"past_k_{i}"] = past[2 * i].numpy()
                        up_feed[f"past_v_{i}"] = past[2 * i + 1].numpy()
                    up_out = C.ort_session(up).run(None, up_feed)
                    print("  vs upstream decode hidden cos",
                          C.cosine(up_out[0], got2[0]))
                del dec

    print("done")


if __name__ == "__main__":
    main()

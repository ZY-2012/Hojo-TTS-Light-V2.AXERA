"""Hojo-TTS-Light-V2 AX650 runtime (numpy + axengine, no torch / onnxruntime).

Pipeline (all heavy parts on NPU):

    reference wav --audio_vae_encode--> ref latents --host Linear+LN--> audio embeds
    reference wav --logmel--> spk_body --host BN+Linear+L2--> speaker embed
    text + audio + speaker embeds --qwen_prefill--> hidden + KV cache
    loop per 80 ms frame:
        hidden --stop_head--> stop prob
        hidden/noise/previous --dit_frame--> scaled latent
        scaled latent --vae_dec_chunk--> 24 kHz PCM chunk (1920 samples)
        unscaled latent --qwen_decode--> next hidden + new KV
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import audio as A

ASSETS = Path(__file__).resolve().parent / "assets"


# ------------------------------------------------------------------ engines
class OnnxEngine:
    """Host-side verification engine (onnxruntime)."""

    def __init__(self, path):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(
            str(path), providers=["CPUExecutionProvider"])
        self.input_names = [i.name for i in self.sess.get_inputs()]
        self.output_names = [o.name for o in self.sess.get_outputs()]

    def run(self, feed):
        return self.sess.run(self.output_names, {k: np.ascontiguousarray(feed[k]) for k in self.input_names})


class AxEngine:
    """AX650 NPU engine (pyaxengine)."""

    def __init__(self, path):
        import axengine as axe
        self.sess = axe.InferenceSession(
            str(path), providers=["AxEngineExecutionProvider"])
        self.input_names = [i.name for i in self.sess.get_inputs()]
        self.output_names = [o.name for o in self.sess.get_outputs()]

    def run(self, feed):
        return self.sess.run(
            self.output_names,
            {k: np.ascontiguousarray(feed[k], np.float32) for k in self.input_names}
            if all(np.issubdtype(np.asarray(feed[k]).dtype, np.floating)
                   for k in self.input_names)
            else {k: np.ascontiguousarray(feed[k]) for k in self.input_names})


# ------------------------------------------------------------------ tokenizer
class HojoTokenizer:
    """SentencePiece + added tokens, matching HojoSentencePieceTokenizer ids."""

    def __init__(self, model_path):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(str(model_path))
        folder = Path(model_path).parent
        self.specials = {"<unk>": 0, "<s>": 1, "</s>": 2, "<pad>": 3}
        cfg_path = folder / "tokenizer_config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text())
            for tid, entry in cfg.get("added_tokens_decoder", {}).items():
                if int(tid) >= 4:
                    self.specials[entry["content"]] = int(tid)
        added = folder / "added_tokens.json"
        if added.is_file():
            for k, v in json.loads(added.read_text()).items():
                self.specials[k] = int(v)
        self._keys = sorted(self.specials, key=len, reverse=True)

    def encode(self, text):
        out, buf, i = [], [], 0
        while i < len(text):
            hit = None
            for k in self._keys:
                if text.startswith(k, i):
                    hit = k
                    break
            if hit is None:
                buf.append(text[i])
                i += 1
                continue
            chunk = "".join(buf)
            if chunk:
                out += list(self.sp.encode(chunk, out_type=int))
            out.append(self.specials[hit])
            buf = []
            i += len(hit)
        chunk = "".join(buf)
        if chunk:
            out += list(self.sp.encode(chunk, out_type=int))
        return out


def _layer_norm(x, w, b, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def _estimate_max_frames(text, max_decode_length=750, max_audio_seconds=300.0):
    text = str(text).strip()
    n_chars = max(1, len(text))
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    if cjk >= 0.3 * n_chars:
        seconds = n_chars / 4.0 + 0.8
    else:
        seconds = n_chars / 12.0 + 0.8
    if max_audio_seconds is not None and max_audio_seconds > 0:
        seconds = min(seconds, float(max_audio_seconds))
    frames = int(seconds * 12.5) + 8
    return max(1, min(int(frames), int(max_decode_length)))


class HojoAX:
    def __init__(self, model_dir=None, assets_dir=None, engine="ax", verbose=True):
        t_init = time.perf_counter()
        self.root = Path(model_dir or ".").resolve()
        self.assets_dir = Path(assets_dir or ASSETS).resolve()
        self.cfg = json.loads((self.assets_dir / "config.json").read_text())
        self.verbose = verbose
        self.engine_kind = engine
        self.sr = int(self.cfg["sample_rate"])
        self.hop = int(self.cfg["hop_length"])
        self.ref_samples = int(self.cfg["ref_samples"])
        self.ref_frames = int(self.cfg["ref_frames"])
        self.spk_frames = int(self.cfg["speaker_mel_frames"])
        self.scale = float(self.cfg["speech_scaling_factor"])
        self.bias = float(self.cfg["speech_bias_factor"])
        self.prefill_buckets = [int(v) for v in self.cfg["prefill_buckets"]]
        self.caps = [int(v) for v in self.cfg["decode_capacities"]]
        self.suffix = ".axmodel" if engine == "ax" else ".onnx"
        self.engines = {}
        self._engines_by_key = {}
        self._records = None
        self._on_run = None

        # tables
        a = self.assets_dir
        self.embed = np.load(a / "embed_tokens.npy").astype(np.float32, copy=False)
        self.vae_to_lm = np.load(a / "vae_to_lm_w.npy").astype(np.float32)
        self.vae_in_norm_w = np.load(a / "vae_input_norm_w.npy").astype(np.float32)
        self.vae_in_norm_b = np.load(a / "vae_input_norm_b.npy").astype(np.float32)
        self.lm_spk_w = np.load(a / "lm_speaker_linear_w.npy").astype(np.float32)
        self.stop_w = np.load(a / "stop_w.npy").astype(np.float32)
        self.stop_b = np.load(a / "stop_b.npy").astype(np.float32)
        self.dit_times = np.load(a / "dit_times.npy").astype(np.float32)
        self.dit_delta = np.load(a / "dit_delta.npy").astype(np.float32)
        self.dit_strength = np.load(a / "dit_strength.npy").astype(np.float32)
        self.dit_step = np.load(a / "dit_step_condition.npy").astype(np.float32)
        self.dit_times_4 = np.load(a / "dit_times_4.npy").astype(np.float32)
        self.dit_delta_4 = np.load(a / "dit_delta_4.npy").astype(np.float32)
        self.dit_strength_4 = np.load(a / "dit_strength_4.npy").astype(np.float32)
        self.dit_step_4 = np.load(a / "dit_step_condition_4.npy").astype(np.float32)
        self.dit_adaln = np.load(a / "dit_adaln_w.npy").astype(np.float32)
        self.qwen_inv_freq = np.load(a / "qwen_inv_freq.npy").astype(np.float32)
        rope_scale = float(self.cfg.get("qwen_rope_scaling", 1.0))
        positions = np.arange(2048, dtype=np.float32)[:, None]
        freqs = positions * self.qwen_inv_freq[None, :]
        rope_emb = np.concatenate([freqs, freqs], axis=-1)
        self.qwen_cos = (np.cos(rope_emb) * rope_scale).astype(np.float32)
        self.qwen_sin = (np.sin(rope_emb) * rope_scale).astype(np.float32)
        self.mel_filter = np.load(a / "mel_filter.npy").astype(np.float32)
        self.mel_window = np.load(a / "mel_window.npy").astype(np.float32)
        self.spk_bn = (
            np.load(a / "spk_bn_mean.npy").astype(np.float32),
            np.load(a / "spk_bn_var.npy").astype(np.float32),
            np.load(a / "spk_bn_w.npy").astype(np.float32),
            np.load(a / "spk_bn_b.npy").astype(np.float32),
            np.load(a / "spk_linear_w.npy").astype(np.float32),
            np.load(a / "spk_linear_b.npy").astype(np.float32),
        )
        tokenizer_dir = a / "tokenizer"
        if not (tokenizer_dir / "tokenizer.model").is_file():
            tokenizer_dir = self.root / "tokenizer"
        self.tok = HojoTokenizer(tokenizer_dir / "tokenizer.model")
        meta_path = self.assets_dir / "vae_stream.json"
        if not meta_path.is_file():
            meta_path = self.root / "audio_vae_decode_chunk.json"
        meta = json.loads(meta_path.read_text())
        self.vae_states = [tuple(int(v) for v in sh) for sh in meta["state_shapes"]]

        p = self.cfg["prompt"]
        self.ids_prefix = self.tok.encode(p["prefix"])
        self.ids_mid = self.tok.encode(p["after_speaker"])
        self.tail_fmt = p["tail_fmt"]
        self._ref_cache = {}
        self.last_timing = {}
        self.init_seconds = time.perf_counter() - t_init

        # eagerly load the common-path engines
        names = ["spk_body", "hojo_dit_frame_cached_4", "audio_vae_decode_chunk"]
        for name in names:
            self._get(name)
        self._get(f"hojo_qwen_prefill_{min(self.prefill_buckets)}")
        self._get(f"hojo_qwen_decode_{min(self.caps)}")

    # ------------------------------------------------------------- engines
    def _path(self, name):
        for cand in (
            self.root / f"{name}{self.suffix}",
            self.root / "models" / f"{name}{self.suffix}",
            self.root / "export" / "onnx" / f"{name}.onnx",
        ):
            if cand.is_file():
                return cand
        raise FileNotFoundError(f"model graph not found: {name}{self.suffix} in {self.root}")

    def _get(self, name):
        if name in self.engines:
            return self.engines[name]
        path = self._path(name)
        cls = AxEngine if path.suffix == ".axmodel" else OnnxEngine
        import gc
        last = None
        for _ in range(4):
            try:
                eng = cls(path)
                self.engines[name] = eng
                return eng
            except Exception as exc:  # noqa: BLE001
                last = exc
                gc.collect()
                time.sleep(0.3)
        raise last

    def _run(self, name, feed):
        eng = self._get(name)
        if self._on_run is not None:
            self._on_run(name, feed)
        return eng.run(feed)

    # ---------------------------------------------------------- reference
    def _speaker_embedding(self, wav16):
        mel = A.logmel(
            wav16, self.mel_filter, self.mel_window,
            n_fft=int(self.cfg["mel"]["n_fft"]),
            hop=int(self.cfg["mel"]["hop"]),
            win_length=int(self.cfg["mel"]["win_length"]),
            eps=float(self.cfg["mel"]["eps"]),
        )
        T = mel.shape[1]
        if T > self.spk_frames:
            mel = mel[:, : self.spk_frames]
            T = self.spk_frames
        lp = np.zeros((1, 80, self.spk_frames), np.float32)
        lp[0, :, :T] = mel
        mask = np.zeros((1, 1, self.spk_frames), np.float32)
        mask[0, 0, :T] = 1.0
        stats = self._run("spk_body", {"logmel": lp, "mask": mask})[0]
        mean, var, w, b, lw, lb = self.spk_bn
        y = (stats - mean) / np.sqrt(var + 1e-5) * w + b
        emb = y @ lw.T + lb
        return (emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)).astype(np.float32)

    def _prepare_reference(self, reference_audio, ref_max_seconds=4.8, normalize_ref=True):
        if isinstance(reference_audio, (str, Path)):
            p = Path(reference_audio)
            try:
                key = (str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns,
                       bool(normalize_ref))
            except OSError:
                key = None
        else:
            key = None
        if key is not None and key in self._ref_cache:
            self.ref_cache_hit = True
            self._ref_timing = {"ref_vae": 0.0, "speaker_enc": 0.0, "ref_total": 0.0}
            return self._ref_cache[key]
        self.ref_cache_hit = False
        t0 = time.perf_counter()
        if isinstance(reference_audio, (str, Path)):
            wav, sr = A.read_wav(reference_audio)
        else:
            wav = np.asarray(reference_audio, dtype=np.float32).reshape(-1)
            sr = self.sr
        if normalize_ref:
            peak = float(np.max(np.abs(wav))) if wav.size else 0.0
            if peak > 1e-8:
                wav = (wav * (0.9 / peak)).astype(np.float32)
        cap = int(min(ref_max_seconds, self.ref_samples / self.sr) * self.sr)
        wav24 = A.resample_to(wav, sr, self.sr)
        if len(wav24) > cap:
            wav24 = wav24[:cap]
        wav24 = np.ascontiguousarray(wav24, dtype=np.float32)
        nframes = max(1, int(math.ceil(len(wav24) / self.hop)))
        x = np.zeros(self.ref_samples, np.float32)
        x[: len(wav24)] = wav24
        t_vae = time.perf_counter()
        lat = self._run("audio_vae_encode", {"wav": x.reshape(1, 1, -1)})[0]
        lat = np.ascontiguousarray(lat.reshape(-1, 64)[:nframes], np.float32)
        t_vae2 = time.perf_counter()

        wav16 = A.resample_to(wav, sr, 16000)
        wav16 = wav16[: 8 * 16000]
        if len(wav16) < 32000:
            reps = int(math.ceil(32001 / max(len(wav16), 1)))
            wav16 = np.tile(wav16, reps)
        t_spk = time.perf_counter()
        spk = self._speaker_embedding(wav16)
        t_spk2 = time.perf_counter()
        self._ref_timing = {
            "ref_vae": t_vae2 - t_vae,
            "speaker_enc": t_spk2 - t_spk,
            "ref_total": time.perf_counter() - t0,
        }
        if key is not None:
            if len(self._ref_cache) > 8:
                self._ref_cache.pop(next(iter(self._ref_cache)))
            self._ref_cache[key] = (lat, spk)
        return lat, spk

    # ------------------------------------------------------------- prompt
    def _prompt_embeds(self, text, ref_lat, spk_emb):
        tail = self.tok.encode(self.tail_fmt.format(text=text))
        ids = self.ids_prefix + [0] + self.ids_mid + [0] * ref_lat.shape[0] + tail
        n = len(ids)
        bucket = next((b for b in self.prefill_buckets if b >= n), None)
        if bucket is None:
            raise ValueError(
                f"prompt too long ({n} > {max(self.prefill_buckets)}); shorten reference/text")
        emb = self.embed[np.asarray(ids, dtype=np.int64)].copy()
        spk_pos = len(self.ids_prefix)
        emb[spk_pos] = (spk_emb @ self.lm_spk_w.T)[0]
        audio_start = spk_pos + 1 + len(self.ids_mid)
        lat_emb = _layer_norm(ref_lat @ self.vae_to_lm.T, self.vae_in_norm_w,
                              self.vae_in_norm_b, eps=1e-5)
        emb[audio_start:audio_start + ref_lat.shape[0]] = lat_emb
        out = np.zeros((1, bucket, int(self.cfg["lm_hidden"])), np.float32)
        out[0, :n] = emb
        return out, n, bucket, ids

    def _dit_conditions(self, spk_emb):
        modulation = np.tensordot(self.dit_adaln, spk_emb[0], axes=([2], [0]))
        modulation = modulation.reshape(4, 1, -1).astype(np.float32)
        return modulation

    @staticmethod
    def _softmax2(logits):
        m = max(logits[0], logits[1])
        e0 = math.exp(logits[0] - m)
        e1 = math.exp(logits[1] - m)
        return e1 / (e0 + e1)

    # -------------------------------------------------------- generation
    def synthesize_stream(self, text, reference_audio, *, seed=42, stop_threshold=0.3,
                          min_decode_length=1, max_decode_length=750,
                          max_audio_seconds=300.0, ref_max_seconds=4.8,
                          max_new_frames=None, diffusion_steps=4, normalize_ref=True):
        """Yield 24 kHz float32 PCM chunks (80 ms = 1920 samples each)."""
        t0 = time.perf_counter()
        text = str(text).strip()
        if not text:
            raise ValueError("text must not be empty")
        if int(diffusion_steps) not in (1, 4):
            raise ValueError("diffusion_steps must be 1 or 4")
        rng = np.random.default_rng(int(seed))
        ref_lat, spk = self._prepare_reference(
            reference_audio, ref_max_seconds, normalize_ref=normalize_ref)
        dit_name = f"hojo_dit_frame_cached_{int(diffusion_steps)}"
        if int(diffusion_steps) == 4:
            dit_times, dit_delta = self.dit_times_4, self.dit_delta_4
            dit_strength, dit_step = self.dit_strength_4, self.dit_step_4
        else:
            dit_times, dit_delta = self.dit_times, self.dit_delta
            dit_strength, dit_step = self.dit_strength, self.dit_step
        t_ref = time.perf_counter()
        embeds, plen, bucket, ids = self._prompt_embeds(text, ref_lat, spk)
        t_prompt = time.perf_counter()

        budget = 2 * _estimate_max_frames(text, max_decode_length, max_audio_seconds)
        if max_new_frames is not None:
            budget = min(budget, int(max_new_frames))
        needed = min(2048, plen + budget - 1)
        cap = next((c for c in self.caps if c >= needed), None)
        if cap is None:
            cap = max(self.caps)
            budget = max(1, min(budget, cap - plen))
        if needed > max(self.caps) and plen > max(self.caps):
            raise ValueError(f"prompt length {plen} exceeds max KV capacity {max(self.caps)}")
        pre_name = f"hojo_qwen_prefill_{bucket}"
        dec_name = f"hojo_qwen_decode_{cap}"
        self._get(pre_name)
        self._get(dec_name)
        self._get(dit_name)

        t_pre = time.perf_counter()
        pre = self._run(pre_name, {"inputs_embeds": embeds})
        t_pre2 = time.perf_counter()
        hidden = np.ascontiguousarray(pre[0][0, plen - 1].reshape(1, 1024), np.float32)
        kvs = []
        for i in range(7):
            kk = np.zeros((1, 4, cap, 128), np.float32)
            vv = np.zeros((1, 4, cap, 128), np.float32)
            kk[0, :, :plen] = pre[1 + 2 * i][0, :, :plen]
            vv[0, :, :plen] = pre[2 + 2 * i][0, :, :plen]
            kvs += [kk, vv]

        modulation = self._dit_conditions(spk)
        states = [np.zeros(sh, np.float32) for sh in self.vae_states]
        previous = np.zeros((1, 64), np.float32)
        frames = 0
        max_stop = 0.0
        reason = f"text_budget_{budget}_max_stop_p0.000"
        t_dit = t_dec = t_vae = 0.0
        ttft = None
        ttfa = None
        t_ar = time.perf_counter()

        for frame in range(1, budget + 1):
            stop_logits = (hidden @ self.stop_w.T + self.stop_b)[0].astype(np.float64)
            stop_prob = self._softmax2(stop_logits)
            max_stop = max(max_stop, stop_prob)
            noise = rng.standard_normal((1, 64)).astype(np.float32)
            td = time.perf_counter()
            scaled = self._run(dit_name, {
                "noise": noise, "hidden": hidden, "previous": previous,
                "times": dit_times, "delta": dit_delta,
                "strength": dit_strength, "step_condition": dit_step,
                "modulation": modulation,
            })[0]
            scaled = np.ascontiguousarray(scaled.reshape(1, 64), np.float32)
            if ttft is None:
                ttft = time.perf_counter() - t_pre
            t_dit += time.perf_counter() - td
            unscaled = (scaled / self.scale - self.bias).astype(np.float32)
            tv = time.perf_counter()
            feed = {"latent": unscaled.reshape(1, 1, 64)}
            for i, st in enumerate(states):
                feed[f"state_in_{i}"] = st
            out = self._run("audio_vae_decode_chunk", feed)
            pcm = np.array(out[0], dtype=np.float32, copy=True).reshape(-1)
            states = [np.array(o, dtype=np.float32, copy=True) for o in out[1:]]
            if ttfa is None:
                ttfa = time.perf_counter() - t_pre
            t_vae += time.perf_counter() - tv
            frames = frame
            yield pcm

            if stop_prob >= stop_threshold and frame >= min_decode_length:
                reason = f"stop_at_{frame}_p{stop_prob:.3f}"
                break
            if plen + frame >= 2048:
                reason = "max_seq_len"
                break
            if frame >= budget:
                reason = f"text_budget_{budget}_max_stop_p{max_stop:.3f}"
                break
            previous = scaled
            td = time.perf_counter()
            pos = plen + frame - 1
            embed = _layer_norm(
                unscaled.reshape(1, 64) @ self.vae_to_lm.T,
                self.vae_in_norm_w, self.vae_in_norm_b, eps=1e-5,
            ).reshape(1, 1, 1024).astype(np.float32)
            mask_add = np.full((1, 1, 1, cap + 1), -30.0, np.float32)
            mask_add[0, 0, 0, :pos] = 0.0
            mask_add[0, 0, 0, cap] = 0.0
            feed = {
                "embed": embed, "mask_add": mask_add,
                "cos": self.qwen_cos[pos].reshape(1, 1, 1, 128).copy(),
                "sin": self.qwen_sin[pos].reshape(1, 1, 1, 128).copy(),
            }
            for i in range(7):
                feed[f"past_k_{i}"] = kvs[2 * i]
                feed[f"past_v_{i}"] = kvs[2 * i + 1]
            dec = self._run(dec_name, feed)
            hidden = np.ascontiguousarray(dec[0].reshape(1, 1024), np.float32)
            for i in range(7):
                kvs[2 * i][0, :, pos, :] = dec[1 + 2 * i][0, :, 0, :]
                kvs[2 * i + 1][0, :, pos, :] = dec[2 + 2 * i][0, :, 0, :]
            t_dec += time.perf_counter() - td

        t_end = time.perf_counter()
        audio_seconds = frames * 0.08
        synth_seconds = t_end - t_pre
        # registration (t_ref - t0) includes vae_enc+speaker; prompt build separate
        self.last_timing = {
            "init_seconds": self.init_seconds,
            "diffusion_steps": int(diffusion_steps),
            "normalize_ref": bool(normalize_ref),
            "ref_cache_hit": self.ref_cache_hit,
            "registration_seconds": t_ref - t0,
            "prompt_seconds": t_prompt - t_ref,
            "prefill_seconds": t_pre2 - t_pre,
            "ttft_latent": ttft,
            "ttfa": ttfa,
            "ar_loop_seconds": t_end - t_pre,
            "dit_seconds": t_dit,
            "lm_decode_seconds": t_dec,
            "vae_decode_seconds": t_vae,
            "total_seconds": t_end - t0,
            "synthesis_seconds": synth_seconds,
            "frames": frames,
            "prompt_tokens": plen,
            "prefill_bucket": bucket,
            "kv_capacity": cap,
            "audio_seconds": audio_seconds,
            "rtf": synth_seconds / max(audio_seconds, 1e-6),
            "stop_reason": reason,
            "seed": int(seed),
            "text": text,
            **self._ref_timing,
        }

    def synthesize(self, text, reference_audio, **kwargs):
        chunks = list(self.synthesize_stream(text, reference_audio, **kwargs))
        return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)

    @staticmethod
    def split_text(text, max_chars=120):
        """Simple sentence split for long inputs (keeps punctuation)."""
        import re
        parts = re.split(r"(?<=[。！？!?；;\n])", text)
        parts = [p.strip() for p in parts if p.strip()]
        out, buf = [], ""
        for p in parts:
            if buf and len(buf) + len(p) > max_chars:
                out.append(buf)
                buf = p
            else:
                buf = (buf + " " + p).strip() if buf and not buf.endswith(("。", "！", "？", "!", "?")) else buf + p
        if buf:
            out.append(buf)
        return out or [text]

# Hojo-TTS-Light-V2 AX650 部署实现

## 1. 模型结构（raw Hojo 路径）

```
参考 wav (≤4.8s) ─ AudioVAE encoder ─ ref latents [60,64] ─ Linear+LayerNorm ─┐
                 └ log-mel(16k) ─ ECAPA speaker ─ BN+Linear+L2 ─ speaker [256] ─┤
text ─ SentencePiece tokenizer ─ embedding ─────────────────────────────────────┤
prompt embeds [TP,1024] ─ Qwen3 7层 prefill ─> hidden + KV (7层, 4 KV heads, 128d)
loop 每帧 80 ms (12.5 Hz):
  hidden ─ stop head ─> stop probability
  hidden + previous + noise + DiT conditions ─ AudioDiT 单步 ─> scaled latent [64]
  scaled latent ─ AudioVAE streaming decoder (18 states) ─> 1920 samples @24 kHz
  unscaled latent ─ Linear+LayerNorm ─ Qwen3 decode ─> next hidden + new KV
```

默认发布包使用全 NPU1 编译（`models/`）；另提供全 NPU3 编译版本（`models_npu3/`）用于速度对比。

与上游导出包一致：HF Guidance-Step 变体使用 `patch_size=1` DiT（不经过 LocEnc），
`locenc/model.safetensors` 不参与推理，因此未部署。

## 2. 静态图与分桶

Pulsar2 要求静态 shape，全部子图按固定 shape 导出：

| 子图 | 静态 shape | NPU |
|---|---|---|
| `audio_vae_encode` | wav `[1,1,115200]` (4.8 s) → latent `[1,60,64]` | NPU1 |
| `audio_vae_decode_chunk` | latent `[1,1,64]` + 18 states → pcm `[1,1920]` + states | NPU1 |
| `spk_body` | logmel `[1,80,801]` + mask `[1,1,801]` → stats `[1,6912]` | NPU1 |
| `hojo_qwen_prefill_256/512` | embeds `[1,TP,1024]` → hidden `[1,TP,1024]` + 14 KV `[1,4,TP,128]` | NPU1 |
| `hojo_qwen_decode_256/512` | embed + mask_add + cos/sin + 14 past KV → hidden + 14 new KV `[1,4,1,128]` | NPU1 |
| `hojo_dit_frame_cached_1` / `_4` | noise/hidden/previous + times/delta/strength/step_condition/modulation → scaled_latent `[1,64]`（4-step 的 `times` 为 `[4,1024]`） | NPU1 |

关键设计：
- `spk_body` 增加 `mask` 输入，InstanceNorm / SE / AttentiveStatsPool 全部按有效帧
  计算，任意长度参考音频与原始变长 PyTorch 推理完全一致（不是简单零填充）。
- `hojo_qwen_decode` 只返回新 token 的 K/V，每帧上传完整 KV cache（256/512 容量），
  下载量从整块 KV 降为约 28 KB。
- mask 用 0 / -30 加性形式，cos/sin 与 Qwen RoPE 表由主机按 `qwen_inv_freq.npy`
  预计算，decode 图无 int64 position 输入。
- AudioVAE encoder/decoder 的 depthwise + dilation>1 卷积在导出前做等价 kernel
  zero-stuff（dilation→1），规避 Pulsar2 8.0 NPU tiler 对齐问题；weight_norm 折叠。
- 流式 VAE decoder 的 `Concat/Slice` 与 18 个显式 state 路径保持 FP32，避免多帧
  状态累加漂移。

## 3. 量化

- 校准集：13 条真实中英文语音（含 6–48 kHz 重采样），走完整 numpy/ONNX 管线记录
  每个子图真实输入：参考 wav / logmel+mask / prompt embeds / 真实 KV cache /
  真实 DiT 帧输入 / VAE 流式 state；`prefill_512` 另用真实 256 prompt 右侧补零补齐。
- Pulsar2 8.0：AX650，激活 U16 / 权重 S8 / 输出 U16，MinMax + SmoothQuant，
  `highest_mix_precision=false`，`compiler.check=0`（不做仿真）。
- 板端逐图对比 FP32 ONNX：166 个浮点张量 min cosine **0.998852**，mean **0.999860**。

## 4. C++ 运行时

`cpp/` 用 AX_ENGINE + STL 复刻 Python SDK 同一流程，无 Python/numpy 依赖：

- `cpp/src/ax_runner.hpp`：按 tensor 名读写 float32 的多输入多输出 AX_ENGINE 封装
- `cpp/src/audio.hpp`：WAV I/O、polyphase 重采样、512 点 FFT、log-mel、npy 读取
- `cpp/src/tokenizer.hpp`：SentencePiece BPE（`models/assets/tokenizer.bin`，
  由 `model_convert/export_cpp_assets.py` 从 `tokenizer.model` 导出，id 与 Python
  tokenizer 逐 token 一致）
- `cpp/src/main.cpp`：参考缓存、prompt 构造、Qwen mask/RoPE/KV、DiT 条件、
  stop head、逐帧 VAE 解码、计时输出
- 相对 Python SDK 省去了每帧 numpy → pyaxengine 对象转换/拷贝开销：
  默认全 NPU1 + 4-step + 参考归一化后 warm zh RTF 0.538 → **0.409**，
  同句总耗时 1.901 s → **1.412 s**（1-step 快模式 RTF 约 0.29）；
  全 NPU3 版本为 RTF **0.325**、总耗时 **1.128 s**。

## 5. 长文本

prompt 支持 ≤512 词元（256/512 两档 prefill），KV cache 支持 512 token；
单段音频约 ≤20 s。超出时使用 `--split` 在句末标点切分，逐段生成后拼接
（音色特征缓存复用，段间只重新 prefill）。

## 6. 复现

```bash
python model_convert/export_onnx.py
python model_convert/export_assets.py
python model_convert/export_dit4.py
python model_convert/export_cpp_assets.py
python model_convert/ref_pipeline.py
python model_convert/make_calib_dit4.py
python model_convert/prepare_compile.py --run
bash cpp/build_ax650.sh
```

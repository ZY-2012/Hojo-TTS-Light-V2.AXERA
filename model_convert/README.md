# Hojo-TTS-Light-V2 → AX650 转换流程

本目录包含从官方 HuggingFace 权重到 AX650 axmodel 的完整可复现脚本。

## 0. 准备

```bash
pip install -r model_convert/REQUIREMENTS.txt
# Pulsar2 8.0 默认路径 /root/.cache/magnetar/pulsar2/8.0
```

上游权重目录（默认 `../../Hojo-TTS-Light-V2`）结构：

```
Hojo-TTS-Light-V2/
  config.json
  tokenizer/{tokenizer.model, tokenizer_config.json, added_tokens.json, ...}
  cuda/llm/{model.safetensors, online_adapters.safetensors}
  cuda/dit/model.safetensors
  cuda/locenc/model.safetensors
  cuda/audio_vae/{config.json, model.safetensors, latent_stats.json}
  cuda/speaker_encoder/{config.json, model.safetensors}
```

官方推理代码（默认 `../../Hojo-TTS-Light-V2-github`）通过环境变量
`HOJO_HF_DIR` / `HOJO_SRC` 覆盖。

## 1. 导出 ONNX 与主机侧表

```bash
python model_convert/export_onnx.py       # VAE enc/dec stream / speaker body / Qwen prefill+decode / DiT 1-step
python model_convert/export_dit4.py       # 4-step DiT（同权重，dt=0.25，默认推理用）
python model_convert/export_assets.py     # embedding / 投影 / BN / 1-step+4-step DiT 条件 / tokenizer
python model_convert/export_cpp_assets.py # tokenizer.bin + cpp/src/hojo_config.h
```

- `audio_vae_encode.onnx`: wav `[1,1,192000]` (8 s) → latent `[1,100,64]`
- `spk_body.onnx`: logmel `[1,80,801]` + mask `[1,1,801]` → ECAPA stats `[1,6912]`
- `audio_vae_decode_chunk.onnx`: latent `[1,1,64]` + 18 conv states → pcm `[1,1920]` + states
- `hojo_qwen_prefill_{256,512}.onnx`: embeds `[1,TP,1024]` → hidden + KV
- `hojo_qwen_decode_{256,512}.onnx`: embed + mask_add + cos/sin + past KV → hidden + new KV
- `hojo_dit_frame_cached_1.onnx` / `hojo_dit_frame_cached_4.onnx`: 1-step / 4-step 蒸馏 AudioDiT
  （同一套权重，4-step 由上游 `DitFrame(steps=4)` 导出，板端默认使用 4-step，可用 `--diffusion-steps 1` 切换）

VAE 所有 depthwise + dilation>1 卷积在导出前做等价的 kernel zero-stuff（dilation→1），
避免 Pulsar2 8.0 NPU tiler 对齐问题；weight_norm 全部折叠。

## 2. 真实语音校准集

```bash
python model_convert/ref_pipeline.py
python model_convert/make_calib_dit4.py
```

运行 numpy+ONNX 管线（与板端同一份 `python/hojo_ax` 代码）遍历真实中英文语音，
记录每个子图的真实输入到 `calib/data/`，并生成板端逐图对比用的 FP32 参考
`export/eval_io/`。`hojo_qwen_prefill_512` 额外用真实 256 prompt 右侧补零
补齐到 12 个样本。

## 3. Pulsar2 量化编译

```bash
python model_convert/prepare_compile.py            # 只生成 config
python model_convert/prepare_compile.py --run      # 编译全部 9 个子图
# 单个：python model_convert/prepare_compile.py --models spk_body --run
```

配置要点：
- `target_hardware=AX650`；`npu_mode`：默认全部子图 NPU1（`HOJO_NPU_MODE=NPU3` 可编译 NPU3 版本）；发布包同时提供 `models/`（NPU1 默认）与 `models_npu3/`（NPU3 对比）
- 默认激活 U16 / 权重 S8 / 输出 U16，`enable_smooth_quant=true`，`highest_mix_precision=false`
- Qwen prefill/decode 开启 `transformer_opt_level=1`
- 流式 VAE decoder 的 `Concat/Slice` 与 18 个 state 路径保持 FP32，避免多帧累加漂移
- `compiler.check=0`（不做仿真，全部上板验证）

产物：`compile/*.axmodel`，日志 `compile/logs/*.log`。

## 4. 板端验证

```bash
# 复制到 models/
cp compile/*.axmodel models/
cp models/audio_vae_decode_chunk.json models/
# 板端逐图精度
python3 python/board_check.py --models models --eval export/eval_io \
    --out reports/board_accuracy.json
# 板端端到端样例与测速（Python SDK，默认 4-step DiT + 参考峰值归一化）
python3 python/run_board_samples.py
python3 python/board_bench.py
# 参考音频默认做峰值归一化（0.9）后送入 VAE/ECAPA；可用 --no-normalize-ref 关闭

# C++ 交叉编译与板端运行
bash cpp/build_ax650.sh
./bin/hojo_tts_ax650 --model-dir models --assets models/assets \
    --text "你好，欢迎使用语音合成模型。" --reference samples/reference_zh.wav \
    --output out.wav --seed 42
```

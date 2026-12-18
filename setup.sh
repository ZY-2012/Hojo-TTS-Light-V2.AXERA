#!/usr/bin/env bash
# Check package files / optional Python runtime. The C++ binary needs no Python.
set -e
cd "$(dirname "$0")"
missing=0
for f in bin/hojo_tts_ax650 models/hojo_dit_frame_cached_4.axmodel models/hojo_dit_frame_cached_1.axmodel \
         models/audio_vae_decode_chunk.json models/assets/config.json models/assets/tokenizer.bin \
         models_npu3/hojo_dit_frame_cached_4.axmodel samples/reference_zh.wav samples/reference_en.wav; do
  if [ ! -e "$f" ]; then
    echo "missing: $f"
    missing=1
  fi
done
if [ "$missing" -ne 0 ]; then
  echo "package incomplete; download bin/, models/, samples/ from HuggingFace first"
  exit 1
fi
echo "models/bin OK: NPU1 $(ls models/*.axmodel | wc -l) axmodels, NPU3 $(ls models_npu3/*.axmodel | wc -l) axmodels, $(ls -lh bin/hojo_tts_ax650 | awk '{print $5}') binary"
if python3 -c "import axengine" 2>/dev/null; then
  echo "axengine OK (Python SDK available; C++ default does not need it)"
else
  echo "axengine not found (only Python SDK --python needs it; C++ inference works without Python)"
fi

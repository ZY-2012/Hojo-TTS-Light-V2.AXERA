#!/bin/bash
# Hojo-TTS-Light-V2.AXERA one-click demo (AX650).
#   bash run_ax650.sh "text" [reference.wav] [output.wav]
#                     [--cpp] [--python] [--npu3] [--seed 42] [--split] [--stream] [--max-new-frames N]
set -e
cd "$(dirname "$0")"
export LD_LIBRARY_PATH=/soc/lib:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1

TEXT="${1:-你好，欢迎使用语音合成模型。}"
REF="${2:-samples/reference_zh.wav}"
OUT="${3:-out.wav}"
if [ $# -ge 3 ]; then shift 3; elif [ $# -ge 2 ]; then shift 2; elif [ $# -ge 1 ]; then shift 1; fi

MODE="cpp"
MODEL_DIR="models"
EXTRA=()
for a in "$@"; do
  case "$a" in
    --cpp) MODE="cpp" ;;
    --python) MODE="python" ;;
    --npu1) MODEL_DIR="models" ;;
    --npu3) MODEL_DIR="models_npu3" ;;
    *) EXTRA+=("$a") ;;
  esac
done
if [ ! -x ./bin/hojo_tts_ax650 ]; then MODE="python"; fi

if [ "$MODE" = "cpp" ]; then
  exec ./bin/hojo_tts_ax650 --model-dir "$MODEL_DIR" --assets models/assets \
      --ref-cache cache/ref --text "$TEXT" --reference "$REF" --output "$OUT" "${EXTRA[@]}"
else
  exec python3 python/demo.py --model-dir "$MODEL_DIR" --assets models/assets \
      --text "$TEXT" --reference "$REF" --output "$OUT" "${EXTRA[@]}"
fi

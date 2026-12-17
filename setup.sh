#!/usr/bin/env bash
# Install Python dependencies required by Hojo-TTS-Light-V2.AXERA.
set -e
python3 -m pip install --upgrade numpy sentencepiece soundfile scipy 2>/dev/null || true
python3 -c "import axengine" 2>/dev/null || {
  echo "axengine not found. Install the axengine wheel shipped with your AX650 BSP, e.g.:"
  echo "  pip3 install --no-index --no-deps axengine-0.1.3-py3-none-any.whl"
}

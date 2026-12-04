#!/bin/bash
# Double-click this file on a Mac to start Retina Count and Map.
# The first time, it sets up its own Python environment (needs an internet connection, about 3 minutes).
cd "$(dirname "$0")"
CHECK="import numpy, scipy, sklearn, skimage, tifffile, PIL, triangle, PySide6"
PY=""
for c in python3.13 python3.12 python3.11 python3; do
  if command -v $c >/dev/null 2>&1 && $c -c "import sys; sys.exit(sys.version_info < (3, 10))" >/dev/null 2>&1; then PY=$c; break; fi
done
if [ -z "$PY" ]; then
  osascript -e 'display dialog "Retina Count and Map needs Python 3 (3.11 to 3.13) from python.org. Please install it from https://www.python.org/downloads/ and then double-click RetinaCountMap_mac.command again." buttons {"OK"}'
  open "https://www.python.org/downloads/"
  exit 1
fi
if [ ! -x ".venv/bin/python" ]; then
  echo "Setting up Retina Count and Map (first run only)..."
  $PY -m venv .venv && .venv/bin/python -m pip install --upgrade pip || { echo "Setup failed - see the messages above."; read -p "Press Enter to close"; exit 1; }
fi
if ! .venv/bin/python -c "$CHECK" >/dev/null 2>&1; then
  echo "Adding the libraries this version needs..."
  .venv/bin/python -m pip install -r requirements.txt || { echo "Setup failed - see the messages above."; read -p "Press Enter to close"; exit 1; }
fi
.venv/bin/python -m rcmap "$@"

#!/bin/bash
# Reference solution: installs the program at /app/read_drawing.py.
set -euo pipefail
APP_DIR="${APP_DIR:-/app}"
cp "$(dirname "$0")/read_drawing.py" "$APP_DIR/read_drawing.py"

#!/bin/bash
# Double-click to start the Mirage sEMG demo (opens your browser).
cd "$(dirname "$0")" || exit 1
./run.sh
echo; echo "Server stopped. You can close this window."

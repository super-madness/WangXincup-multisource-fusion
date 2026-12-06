#!/bin/bash
set -euo pipefail
cd /app/program/solution
exec python3 -B src/main.py "$@"

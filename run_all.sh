#!/usr/bin/env bash
# Download FDIC data, build the SQLite database, train and test the model.
set -euo pipefail
cd "$(dirname "$0")"
python3 src/download.py
python3 src/build_db.py
python3 src/model.py
python3 src/governance.py

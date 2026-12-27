#!/bin/sh
# Installs everything into this folder, then runs a self-test on fake images.
set -e
cd "$(dirname "$0")"
python3 -c 'import sys; sys.exit(sys.version_info < (3,10))' || { echo "Python 3.10 or newer is needed."; exit 1; }
[ -d venv ] || python3 -m venv venv
venv/bin/python -m pip install --upgrade pip
venv/bin/python -m pip install -r requirements.txt
venv/bin/python pneumonia_model.py demo
echo "Setup finished. Start the app with: venv/bin/python app.py"

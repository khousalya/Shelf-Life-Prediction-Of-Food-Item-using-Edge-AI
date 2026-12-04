#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
sudo apt update
sudo apt install -y python3-venv python3-pip python3-picamera2 python3-smbus i2c-tools
python3 -m venv --system-site-packages .venv-pi
. .venv-pi/bin/activate
python -m pip install --upgrade pip
python -m pip install -r deploy/raspberry-pi/requirements.txt
echo "Now install a TFLite runtime wheel compatible with this OS/Python, then run:"
echo "  .venv-pi/bin/python tools/camera_diagnostic.py --capture"
echo "  .venv-pi/bin/python tools/pi_hardware.py"

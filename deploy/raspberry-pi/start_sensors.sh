#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
if [[ ! -x .venv-pi/bin/python ]]; then
  echo "Run deploy/raspberry-pi/setup.sh first" >&2
  exit 1
fi
if [[ -f deploy/raspberry-pi/.env ]]; then
  set -a
  . deploy/raspberry-pi/.env
  set +a
fi
exec .venv-pi/bin/python tools/pi_sensor_agent.py

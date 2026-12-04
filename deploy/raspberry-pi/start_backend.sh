#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
if [[ ! -x .venv-pi/bin/waitress-serve ]]; then
  echo "Run deploy/raspberry-pi/setup.sh first" >&2
  exit 1
fi
if [[ ! -f deploy/raspberry-pi/.env ]]; then
  echo "Copy .env.example to deploy/raspberry-pi/.env and configure credentials" >&2
  exit 1
fi
set -a
. deploy/raspberry-pi/.env
set +a
exec .venv-pi/bin/waitress-serve --host="${HOST:-0.0.0.0}" --port="${PORT:-8000}" --threads=2 --call "shelflife:create_app"

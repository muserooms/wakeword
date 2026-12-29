#!/bin/sh
# Trains a wake word from the ZIP an Echo Show with MuseRooms sends: sh train.sh voice.zip wake.mrwake
# Run it again after a stop and it goes on where it was.
set -eu

fail() { echo "NOT STARTED: $*" >&2; exit 1; }

[ $# -eq 2 ] || fail "usage: sh train.sh RECORDINGS.zip OUT.mrwake"
case $1 in /*) zip=$1 ;; *) zip=$PWD/$1 ;; esac
case $2 in /*) out=$2 ;; *) out=$PWD/$2 ;; esac
[ -f "$zip" ] || fail "$1 is not there."
cd "$(dirname "$0")"

python=${PYTHON:-python3}
"$python" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null || fail "Python 3.10 or later is needed."

# The public files are 1 GB; unpacked, and with what is made from them, up to 3 GB.
if [ ! -d work/materials ]; then
  free=$(df -Pk . | awk 'NR == 2 { print int($4 / 1024) }')
  [ "$free" -ge 3000 ] || fail "3 GB of free disk are needed; there are $free MB."
fi
if [ -r /proc/meminfo ]; then
  memory=$(awk '/^MemAvailable/ { print int($2 / 1024) }' /proc/meminfo)
  [ "$memory" -ge 1500 ] || fail "1.5 GB of free memory are needed; there are $memory MB."
fi

mkdir -p work
# Some systems have no venv, or one without pip: then the packages go into a folder of their own.
if [ -x work/venv/bin/python ] || "$python" -m venv work/venv >/dev/null 2>&1; then
  runs=$PWD/work/venv/bin/python
  "$runs" -c 'import numpy, onnxruntime' 2>/dev/null ||
    "$runs" -m pip install -q --disable-pip-version-check --only-binary :all: -r requirements.txt ||
    fail "the packages in requirements.txt could not be installed."
else
  rm -rf work/venv
  runs=$python
  PYTHONPATH=$PWD/work/packages
  export PYTHONPATH
  "$runs" -c 'import numpy, onnxruntime' 2>/dev/null || {
    "$runs" -m pip --version >/dev/null 2>&1 || fail "Python has neither venv nor pip."
    "$runs" -m pip install -q --disable-pip-version-check --only-binary :all: --target work/packages -r requirements.txt ||
      fail "the packages in requirements.txt could not be installed."
  }
fi
exec "$runs" -u -m wakeword train --recordings "$zip" --out "$out"

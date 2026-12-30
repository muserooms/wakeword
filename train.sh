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

# The public files are 1 GB; unpacked, and with what is made from them, up to 3 GB.
if [ ! -d work/materials ]; then
  free=$(df -Pk . | awk 'NR == 2 { print int($4 / 1024) }')
  [ "$free" -ge 3000 ] || fail "3 GB of free disk are needed; there are $free MB."
fi
# Only a word on it: a VM often says it has less than it gives when asked for it.
if [ -r /proc/meminfo ]; then
  memory=$(awk '/^MemAvailable/ { print int($2 / 1024) }' /proc/meminfo)
  [ "${memory:-1500}" -ge 1500 ] || echo "NOTE: $memory MB of memory are free, less than 1.5 GB. It goes on; if it is killed, run the same line again." >&2
fi

has_packages() { "$1" -c 'import numpy, onnxruntime' 2>/dev/null; }
install() { "$@" -q --disable-pip-version-check --only-binary :all: -r requirements.txt 2>>work/setup.log; }

# Sets up the packages for the Python $1, and $runs to run with them. Nothing half made is left for the next run.
set_up() {
  if "$1" -m venv work/venv >>work/setup.log 2>&1; then
    runs=$PWD/work/venv/bin/python
    install "$runs" -m pip install && has_packages "$runs" && return 0
  else
    # Some systems have no venv, or one without pip: then the packages go into a folder of their own.
    rm -rf work/venv
    runs=$1
    PYTHONPATH=$PWD/work/packages
    export PYTHONPATH
    install "$runs" -m pip install --target work/packages && has_packages "$runs" && return 0
    unset PYTHONPATH
  fi
  rm -rf work/venv work/packages
  return 1
}

# The newest Python is often one the packages are not made for yet: the first that takes them is used.
pythons=${PYTHON:-python3.13 python3.12 python3.14 python3.11 python3.10 python3}
mkdir -p work
runs=
tried=
# What an earlier run set up is used again, if it works.
if [ -x work/venv/bin/python ] && has_packages work/venv/bin/python; then
  runs=$PWD/work/venv/bin/python
elif [ -d work/packages ]; then
  PYTHONPATH=$PWD/work/packages
  export PYTHONPATH
  for python in $pythons; do
    if has_packages "$python"; then runs=$python; break; fi
  done
  [ -n "$runs" ] || unset PYTHONPATH
fi
if [ -z "$runs" ]; then
  rm -rf work/venv work/packages
  : >work/setup.log
  for python in $pythons; do
    "$python" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null || continue
    tried="$tried $python"
    if set_up "$python"; then break; fi
    runs=
  done
fi
if [ -z "$runs" ]; then
  [ -n "$tried" ] || fail "Python 3.10 or later is needed."
  tail -n 5 work/setup.log >&2
  fail "the packages in requirements.txt could not be installed with$tried. Python 3.13 is a safe choice."
fi
echo "runs with $("$runs" --version)"
exec "$runs" -u -m wakeword train --recordings "$zip" --out "$out"

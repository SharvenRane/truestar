#!/usr/bin/env bash
# Run one JAX or TensorFlow worker inside the WSL venv "bench": wsl_run.sh <jax|tf> <worker args...>
set -e
. "$HOME/venvs/bench/bin/activate"
export TF_CPP_MIN_LOG_LEVEL=2
export FB_IN_WSL=1
cd "$(dirname "$0")"
fw="$1"; shift
if [ "$fw" = tf ]; then
  # TensorFlow 2.21 does not find the CUDA 12 wheels' libcusolver.so.11 on its own in this venv
  # (jax[cuda13] shares it), and then silently runs on the CPU. Point the loader at the cu12 libs.
  nv="$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia"
  for d in "$nv"/*/lib; do case "$d" in */cu13/lib) ;; *) LD_LIBRARY_PATH="$d:$LD_LIBRARY_PATH";; esac; done
  export LD_LIBRARY_PATH
fi
exec python "${FB_SCRIPT:-fb_${fw}.py}" "$@"

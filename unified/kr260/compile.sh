#!/bin/bash
# usage: kr260/compile.sh <deploy dir inside unified/> <size>
U=$(cd "$(dirname "$0")/.." && pwd)
docker run --rm --cpus 12 -u $(id -u):$(id -g) -e HOME=/tmp -e OMP_NUM_THREADS=12 -v "$U":/w -w /w xilinx/vitis-ai-cpu:2.5 \
  bash -c "source /opt/vitis_ai/conda/etc/profile.d/conda.sh; conda activate vitis-ai-pytorch; python kr260/quantize.py $1 $2"

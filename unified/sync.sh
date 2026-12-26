#!/bin/bash
# Copy the training code to the cluster through Herdr.
cd "$(dirname "$0")"; D=${1:-snapshotable/unigen}
for f in core.py cond.py data.py flow.py evaluate.py train.py download.sh; do hc file write --on cluster $D/$f < $f >/dev/null || echo "FAILED $f"; done
hc file write --on cluster $D/qd_metrics/metrics.py < ../quick_draw/vae/hand_tuned/metrics.py >/dev/null

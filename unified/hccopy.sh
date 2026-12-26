#!/bin/bash
# Copy files of any size through Herdr (which caps a transfer at 8 MB), checksum verified.
#   hccopy.sh get <machine> <remote file> <local file>
#   hccopy.sh put <machine> <local file> <remote file>
set -e; M=$2; B=5242880; J=6
if [ "$1" = get ]; then
  T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
  N=$(hc exec --on $M stat -c %s "$3"); K=$(( (N + B - 1) / B ))
  seq 0 $((K-1)) | xargs -P $J -I{} sh -c "hc exec --on $M --timeout 120 dd if='$3' bs=$B skip={} count=1 status=none | cat > '$T/{}'"
  for i in $(seq 0 $((K-1))); do cat "$T/$i"; done > "$4"
  L=$(sha256sum < "$4"); R=$(hc exec --on $M sh -c "sha256sum < '$3'")
else
  N=$(stat -c %s "$3"); K=$(( (N + B - 1) / B ))
  hc exec --on $M sh -c "mkdir -p \"\$(dirname '$4')\" && truncate -s $N '$4'"
  seq 0 $((K-1)) | xargs -P $J -I{} sh -c "dd if='$3' bs=$B skip={} count=1 status=none | hc exec --on $M --timeout 120 -i dd of='$4' bs=$B seek={} conv=notrunc iflag=fullblock status=none"
  L=$(sha256sum < "$3"); R=$(hc exec --on $M sh -c "sha256sum < '$4'")
fi
[ "$L" = "$R" ] && echo "ok $3 -> $4 ($N bytes)" || { echo "CHECKSUM MISMATCH $3"; exit 1; }

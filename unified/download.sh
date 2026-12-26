#!/bin/bash
# Download the raw datasets into $1 (default ./raw). Safe to re-run: finished files are skipped.
D=${1:-raw}; mkdir -p "$D/quickdraw" "$D/mnist" "$D/fashion"; cd "$D" || exit 1
get() { [ -s "$2" ] || { curl -sSfL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"; } || echo "FAILED $2"; }
export -f get
{
  for c in "cat" "basketball" "bird" "sword" "ice cream" "mug" "fish" "stop sign" "airplane" "car" "truck" "dog" \
           "frog" "horse" "cruise ship" "t-shirt" "pants" "sweater" "shoe" "purse"; do
    printf '%s\t%s\n' "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/${c// /%20}.npy" "quickdraw/$c.npy"
  done
  for f in train-images-idx3 train-labels-idx1 t10k-images-idx3 t10k-labels-idx1; do
    printf '%s\t%s\n' "https://ossci-datasets.s3.amazonaws.com/mnist/$f-ubyte.gz" "mnist/$f-ubyte.gz"
    printf '%s\t%s\n' "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/$f-ubyte.gz" "fashion/$f-ubyte.gz"
  done
  printf '%s\t%s\n' "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz" "cifar-10-python.tar.gz"
} | xargs -d '\n' -P 6 -I{} bash -c 'IFS=$'"'\t'"' read -r u f <<< "$1"; get "$u" "$f"' _ {}
md5sum -c <<'SUMS'
c58f30108f718f92721af3b95e74349a  cifar-10-python.tar.gz
f68b3c2dcbeaaa9fbdd348bbdeb94873  mnist/train-images-idx3-ubyte.gz
d53e105ee54ea40749a09fcbcd1e9432  mnist/train-labels-idx1-ubyte.gz
9fb629c4189551a2d022fa330f9573f3  mnist/t10k-images-idx3-ubyte.gz
ec29112dd5afa0611ce80d1b7f02629c  mnist/t10k-labels-idx1-ubyte.gz
8d4fb7e6c68d591d4c3dfef9ec88bf0d  fashion/train-images-idx3-ubyte.gz
25c81989df183df01b3e8a0aad5dffbe  fashion/train-labels-idx1-ubyte.gz
bef4ecab320f06d8554ea6380940ec79  fashion/t10k-images-idx3-ubyte.gz
bb300cfdad3c16e7a12a480ee83cd310  fashion/t10k-labels-idx1-ubyte.gz
SUMS
ls quickdraw | wc -l

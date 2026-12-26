#!/bin/zsh
# usage: run.sh <export folder>     (xcodebuild, because `swift build` doesn't compile MLX's Metal shaders)
F=${1:A}; cd ${0:A:h}
xcodebuild -quiet -scheme parity -configuration Release -destination 'platform=macOS' -derivedDataPath .build/xcode build || exit 1
.build/xcode/Build/Products/Release/parity $F

#!/bin/sh
set -eu

dest=${1:-models/gigaam-v3-ctc-int8}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
base=https://huggingface.co/istupakov/gigaam-v3-onnx/resolve/7f6d12bba540bd0b3bb1c198ad18d7e5b0f043c2

for name in config.json v3_vocab.txt v3_ctc.int8.onnx LICENSE.txt; do
    curl -fsSL --retry 2 --max-time 300 "$base/$name" -o "$tmp/$name"
done
(
    cd "$tmp"
    cat <<'HASHES' | sha256sum -c -
a1f7fafb2f1c5ebc540390e9236370bbb2cdf38eb3b680c6981f10fd35bd2899  config.json
a9143c30844d3c0bee3e9e927e4084774eb1b9eeaafc473b2c4521e4911a7c07  v3_vocab.txt
ceb61454e2e1a2dec5872cbac1de0fe0a4271d1148f6b26b5bda53ff30a12acd  v3_ctc.int8.onnx
f00de6715714c7a63d08639cdbfaa40224eefc407302614bd19f1a8b98c875aa  LICENSE.txt
HASHES
)
mkdir -p "$dest"
for name in config.json v3_vocab.txt v3_ctc.int8.onnx LICENSE.txt; do
    install -m 0644 "$tmp/$name" "$dest/$name"
done

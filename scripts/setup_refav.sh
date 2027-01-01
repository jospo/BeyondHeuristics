#!/usr/bin/env bash
# Download RefAV at the version of the paper, apply our patch and install it.
set -euo pipefail
cd "$(dirname "$0")/../third_party"
if [ -e RefAV ]; then
  echo "third_party/RefAV already exists; delete it to install RefAV again" >&2
  exit 1
fi
git clone https://github.com/CainanD/RefAV.git
git -C RefAV checkout --quiet 5c5be6439ce59b61a31d56431a79a8a04bba33fa
git -C RefAV apply ../refav.patch
python -m pip install --editable RefAV

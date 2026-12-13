#!/bin/bash
set -e
REPO=https://github.com/CU-DitecT/ECML-PKDD22-TrafficFlowGAN.git
COMMIT=5a648719c1610a2c8aadc3c504e2298160b8408c
DEST="$(cd "$(dirname "$0")" && pwd)/trafficflowgan"
TMP=$(mktemp -d)
git clone --quiet "$REPO" "$TMP/src_repo"
git -C "$TMP/src_repo" checkout --quiet "$COMMIT"
mkdir -p "$DEST/src/layers" "$DEST/src/models"
for f in src/models/flow_learning_z.py src/layers/fully_connected.py src/layers/physics.py src/layers/discriminator.py; do
  cp "$TMP/src_repo/$f" "$DEST/$f"
done
touch "$DEST/src/__init__.py" "$DEST/src/layers/__init__.py" "$DEST/src/models/__init__.py"
rm -rf "$TMP"
echo "TrafficFlowGAN files at $DEST (commit $COMMIT)"

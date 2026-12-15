#!/bin/bash
# Install BUSTLE (baselines/classification/bustle.py) into external/bustle: the authors' repository at the
# pinned commit (its prebuilt jars are used, nothing is compiled), with the libgfortran.so.3 and
# libquadmath.so.0 that jblas needs for the local search unpacked from its dlibs.zip into
# external/bustle/dlibs (put on LD_LIBRARY_PATH by bustle.py; no sudo/ldconfig as in BUSTLE's README).
#
# Usage, from the repository root:
#   bash scripts/setup_bustle.sh
# Needs git, unzip and a JDK >= 11 with the jdk.compiler module (java runs BustleRunner.java from source);
# set BUSTLE_JAVA if that java is not the first on PATH.

set -euo pipefail

COMMIT="e945ad648036a05d788fe72f92b1ce6a41ddd98b"
URL="https://github.com/pigozzif/BUSTLESTLLearningFromData.git"
DEST="${BUSTLE_HOME:-external/bustle}"

if [[ ! -d "$DEST/.git" ]]; then
    mkdir -p "$(dirname "$DEST")"
    git clone --quiet "$URL" "$DEST"
fi
git -C "$DEST" fetch --quiet origin "$COMMIT" 2>/dev/null || true
git -C "$DEST" checkout --quiet "$COMMIT"

unzip -oq "$DEST/dlibs.zip" -d "$DEST"
ln -sf libgfortran.so.3.0.0 "$DEST/dlibs/libgfortran.so.3"
ln -sf libquadmath.so.0.0.0 "$DEST/dlibs/libquadmath.so.0"

JAVA="${BUSTLE_JAVA:-java}"
if ! "$JAVA" --list-modules 2>/dev/null | grep -q '^jdk.compiler'; then
    echo "warning: $JAVA has no jdk.compiler module (a JRE?); BUSTLE needs a JDK >= 11 (set BUSTLE_JAVA)" >&2
fi
echo "BUSTLE $COMMIT in $DEST; $("$JAVA" -version 2>&1 | head -1)"

#!/usr/bin/env bash
# Copy the two custom OPP vendors out of the extracted image into a path that is
# visible from both the host and the proot guest. This avoids the CANN 9.3
# built-in op schema shadowing the image's custom operator package.
#
# Usage:
#   scripts/setup_native_opp.sh [--refresh]
#
# The resulting paths must be present before Python starts:
#   ASCEND_CUSTOM_OPP_PATH=<review>/custom_transformer:<review>/fla_probe
#   LD_LIBRARY_PATH=<review>/custom_transformer/op_api/lib:<review>/fla_probe/op_api/lib:$LD_LIBRARY_PATH
set -euo pipefail

ROOTFS="${Q4_ROOTFS:-/data/vllm-ascend/rootfs}"
REVIEW="${Q4_REVIEW_DIR:-/data/q4-review}"
CUSTOM_SRC="$ROOTFS/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
FLA_SRC="$ROOTFS/usr/local/python3.12.13/lib/python3.12/site-packages/fla_npu/opp/vendors/fla_npu_transformer"
CUSTOM_DST="$REVIEW/custom_transformer"
FLA_DST="$REVIEW/fla_probe"

if [[ "${1:-}" == "--refresh" ]]; then
  REFRESH=1
else
  REFRESH=0
fi

[[ -d "$CUSTOM_SRC" ]] || { echo "missing custom vendor: $CUSTOM_SRC" >&2; exit 1; }
[[ -d "$FLA_SRC" ]] || { echo "missing fla vendor: $FLA_SRC" >&2; exit 1; }
mkdir -p "$REVIEW"

copy_vendor() {
  local src="$1" dst="$2" name="$3"
  if [[ -e "$dst" && "$REFRESH" -eq 0 ]]; then
    echo "keeping existing $name: $dst"
  else
    rm -rf -- "$dst"
    cp -a -- "$src" "$dst"
    echo "copied $name: $src -> $dst"
  fi
  [[ -d "$dst/op_api/lib" ]] || { echo "bad $name vendor (no op_api/lib): $dst" >&2; exit 1; }
}

copy_vendor "$CUSTOM_SRC" "$CUSTOM_DST" custom_transformer
copy_vendor "$FLA_SRC" "$FLA_DST" fla_probe

cat <<EOF

Use these environment values inside the extracted-image shell before Python:

  export ASCEND_CUSTOM_OPP_PATH="$CUSTOM_DST:$FLA_DST"
  export LD_LIBRARY_PATH="$CUSTOM_DST/op_api/lib:$FLA_DST/op_api/lib:\$LD_LIBRARY_PATH"

The start wrapper scripts/start_vllm.sh sets these by default.
EOF

#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
AMGX_DIR=${AMGX_DIR:-"$REPO/build-hip/install"}
AMGX_DIR=$(realpath "$AMGX_DIR")
export AMGX_DIR AMGX_BUILD_DIR="$AMGX_DIR"
export PIP_NO_CACHE_DIR=1
for dep in python3 git cc; do command -v "$dep" >/dev/null || { echo "缺少依赖: $dep" >&2; exit 1; }; done
for dep in include/amgx_c.h lib/libamgxsh.so; do
  test -f "$AMGX_DIR/$dep" || { echo "缺少 $AMGX_DIR/$dep；请先编译安装 AMGX，或指定 AMGX_DIR" >&2; exit 1; }
done
python3 -m venv "$HERE/.venv"
PY="$HERE/.venv/bin/python"
"$PY" -m pip install --disable-pip-version-check -r "$HERE/requirements_linux.txt"
REV=6229ff008ee5a264cfc1799eeb2f83d96da0aadc
SOURCE="$HERE/.upstream/pyamgx"
if [ ! -d "$SOURCE/.git" ]; then
  mkdir -p "$SOURCE"
  git -C "$SOURCE" init -q
  git -C "$SOURCE" remote add origin https://github.com/shwina/pyamgx.git
  git -C "$SOURCE" fetch --depth 1 origin "$REV"
  git -C "$SOURCE" checkout -q --detach FETCH_HEAD
fi
test "$(git -C "$SOURCE" rev-parse HEAD)" = "$REV" || { echo '上游提交不符，拒绝构建' >&2; exit 1; }
git -C "$SOURCE" diff --exit-code HEAD --
# Upstream setup.py is untouched. Its include/library directories come from
# AMGX_DIR and AMGX_BUILD_DIR; set ELF rpath explicitly for process-local loading.
export LDFLAGS="${LDFLAGS:-} -Wl,-rpath,$AMGX_DIR/lib"
"$PY" -m pip install --no-build-isolation --no-deps --force-reinstall "$SOURCE"
git -C "$SOURCE" diff --exit-code HEAD --
mkdir -p "$HERE/results"
"$PY" "$HERE/linux_metadata.py" --amgx-dir "$AMGX_DIR" --source "$SOURCE" --output "$HERE/results/linux_install.json"
echo "安装完成：bash $HERE/run_demo_linux.sh"

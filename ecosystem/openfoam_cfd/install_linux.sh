#!/usr/bin/env bash
# Ubuntu 24.04: install the runtime and matching headers, then build only this plugin.
set -eo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
AMGX_DIR=$(realpath -m "${AMGX_DIR:-$ROOT/../../build-hip/install}")
CACHE=${AMGX_FOAM_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/amgx-openfoam}
LIBBIN=${AMGX_FOAM_LIBBIN:-$ROOT/lib}
mkdir -p "$ROOT/results" "$CACHE" "$LIBBIN"
exec > >(tee "$ROOT/results/install_linux.log") 2>&1
source /etc/os-release
if [[ $ID != ubuntu || $VERSION_ID != 24.04 ]]; then
    echo 'This installer targets Ubuntu 24.04 distribution packages.' >&2; exit 1
fi
for file in include/amgx_c.h include/amgx_config.h lib/libamgxsh.so; do
    [[ -r "$AMGX_DIR/$file" ]] || { echo "Missing read-only AMGX dependency: $AMGX_DIR/$file" >&2; exit 1; }
done
before=$(sha256sum "$AMGX_DIR/lib/libamgxsh.so" | cut -d' ' -f1)
packages=(openfoam build-essential dpkg-dev python3-numpy)
missing=()
for package in "${packages[@]}"; do
    [[ $(dpkg-query -W -f='${db:Status-Status}' "$package" 2>/dev/null || true) == installed ]] || missing+=("$package")
done
if ((${#missing[@]})); then
    if ((EUID==0)); then privileged=(); else privileged=(sudo); fi
    "${privileged[@]}" apt-get update
    "${privileged[@]}" apt-get install -y --no-install-recommends "${missing[@]}"
fi
binary_version=$(dpkg-query -W -f='${Version}' openfoam)
source_version=$(dpkg-query -W -f='${source:Version}' openfoam)
[[ -n $source_version ]] || source_version=$binary_version
upstream=${source_version#*:}; upstream=${upstream%%-*}
matching_source() {
    [[ -f $1/debian/changelog && -f $1/etc/bashrc && -x $1/wmake/wmake ]] &&
    [[ $(dpkg-parsechangelog -l "$1/debian/changelog" -S Version) == "$source_version" ]]
}
FOAM_SOURCE=${OPENFOAM_SOURCE:-}
if [[ -n $FOAM_SOURCE ]]; then
    matching_source "$FOAM_SOURCE" || { echo 'OPENFOAM_SOURCE does not match the installed source version' >&2; exit 1; }
else
    for candidate in "/opt/amgx-openfoam-lab/openfoam-$upstream" "$CACHE/openfoam-$upstream"; do
        if matching_source "$candidate"; then FOAM_SOURCE=$candidate; break; fi
    done
fi
if [[ -z $FOAM_SOURCE ]]; then
    # An isolated source index: never edit /etc/apt/sources.list or rebuild OpenFOAM.
    download="$CACHE/download-$source_version"
    mkdir -p "$download/apt-lists/partial"
    cat > "$download/sources.list" <<EOF
deb-src http://archive.ubuntu.com/ubuntu noble universe
deb-src http://archive.ubuntu.com/ubuntu noble-updates universe
deb-src http://security.ubuntu.com/ubuntu noble-security universe
EOF
    apt_options=(-o "Dir::Etc::sourcelist=$download/sources.list" -o Dir::Etc::sourceparts=- -o "Dir::State::lists=$download/apt-lists")
    apt-get "${apt_options[@]}" update
    (cd "$download" && apt-get "${apt_options[@]}" source "openfoam=$source_version")
    FOAM_SOURCE="$CACHE/openfoam-$upstream"
    [[ ! -e $FOAM_SOURCE ]] || { echo "Unexpected existing source: $FOAM_SOURCE" >&2; exit 1; }
    mv "$download/openfoam-$upstream" "$FOAM_SOURCE"
    rm -rf -- "$download"  # Only our temporary source download/index, not system apt data.
    matching_source "$FOAM_SOURCE" || { echo 'Downloaded source version mismatch' >&2; exit 1; }
fi
FOAM_SOURCE=$(realpath "$FOAM_SOURCE")
FOAM_NATIVE_LIBDIR=$(dirname "$(dpkg-query -L libopenfoam | awk '/\/libOpenFOAM.so$/{print;exit}')")
[[ -r $FOAM_NATIVE_LIBDIR/libOpenFOAM.so ]] || { echo 'Cannot locate distribution libOpenFOAM.so' >&2; exit 1; }
export AMGX_DIR AMGX_FOAM_LIBBIN="$LIBBIN" FOAM_NATIVE_LIBDIR
export WM_PROJECT_USER_DIR="$CACHE/user"
# OpenFOAM's own environment does not support nounset.
set +e
source "$FOAM_SOURCE/etc/bashrc"
set -e
[[ $WM_PROJECT_DIR == "$FOAM_SOURCE" && -x $WM_DIR/wmake && $WM_PRECISION_OPTION == DP && $WM_LABEL_SIZE == 32 ]] || {
    echo 'OpenFOAM environment did not initialize as matching DP/Int32' >&2; exit 1;
}
export FOAM_ETC=/usr/share/openfoam/etc
export FOAM_LIBBIN="$FOAM_NATIVE_LIBDIR"
export PATH="/usr/bin:$PATH"
export LD_LIBRARY_PATH="$LIBBIN:$AMGX_DIR/lib:$FOAM_NATIVE_LIBDIR:${LD_LIBRARY_PATH:-}"
if [[ ! -x $FOAM_SOURCE/platforms/tools/${WM_ARCH}${WM_COMPILER}/wmkdepend ]]; then
    (cd "$FOAM_SOURCE" && wmake/src/Allmake)
fi
for component in OpenFOAM OSspecific/POSIX; do
    if [[ ! -d $FOAM_SOURCE/src/$component/lnInclude ]]; then
        wmakeLnInclude "$FOAM_SOURCE/src/$component"
    fi
done
ldd "$AMGX_DIR/lib/libamgxsh.so" | tee "$ROOT/results/amgx_dependencies.log"
if grep -q 'not found' "$ROOT/results/amgx_dependencies.log"; then
    echo 'Install the native ROCm runtime required by this AMGX build first.' >&2; exit 1
fi
printf 'OpenFOAM binary/source: %s / %s\nHeaders: %s\nAMGX_DIR: %s\n' "$binary_version" "$source_version" "$FOAM_SOURCE" "$AMGX_DIR"
(cd "$ROOT/plugin" && wmake libso)
[[ -r $LIBBIN/libamgxFoamSolver.so ]] || exit 1
ldd "$LIBBIN/libamgxFoamSolver.so" | tee "$ROOT/results/plugin_dependencies.log"
if grep -q 'not found' "$ROOT/results/plugin_dependencies.log"; then exit 1; fi
# Keep generated machine-specific settings outside tracked sources.
{
    printf 'export AMGX_DIR=%q\n' "$AMGX_DIR"
    printf 'export AMGX_FOAM_ROOT=%q\n' "$ROOT"
    printf 'export AMGX_FOAM_LIBBIN=%q\n' "$LIBBIN"
    printf 'export FOAM_NATIVE_LIBDIR=%q\n' "$FOAM_NATIVE_LIBDIR"
    printf 'export WM_PROJECT_USER_DIR=%q\n' "$CACHE/user"
    printf '_amgx_saved_options=$-\nset +e\nsource %q\n' "$FOAM_SOURCE/etc/bashrc"
    printf 'if [[ $_amgx_saved_options == *e* ]]; then set -e; fi\nunset _amgx_saved_options\n'
    printf '[[ $WM_PROJECT_DIR == %q && $WM_PRECISION_OPTION == DP && $WM_LABEL_SIZE == 32 ]] || return 1\n' "$FOAM_SOURCE"
    printf 'export FOAM_ETC=/usr/share/openfoam/etc\n'
    printf 'export FOAM_LIBBIN=%q\n' "$FOAM_NATIVE_LIBDIR"
    printf 'export PATH="/usr/bin:$PATH"\n'
    printf 'export LD_LIBRARY_PATH="%s:%s/lib:%s:${LD_LIBRARY_PATH:-}"\n' "$LIBBIN" "$AMGX_DIR" "$FOAM_NATIVE_LIBDIR"
    printf 'export AMGX_FOAM_CONFIG=%q\n' "$ROOT/config/amgx.json"
} > "$ROOT/.linux-env.sh"
after=$(sha256sum "$AMGX_DIR/lib/libamgxsh.so" | cut -d' ' -f1)
[[ $before == "$after" ]] || { echo 'Read-only AMGX dependency changed' >&2; exit 1; }
printf 'Installed plugin: %s/libamgxFoamSolver.so\nAMGX SHA256 unchanged: %s\n' "$LIBBIN" "$after"

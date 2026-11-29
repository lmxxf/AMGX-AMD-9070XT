#!/bin/bash
set -o pipefail
source /opt/amgx-openfoam-lab/project/scripts/env.sh
set -e
mkdir -p "$AMGX_LAB_LIB"
cd "$WM_PROJECT_DIR"
wmake/src/Allmake
wmakeLnInclude src/OpenFOAM
wmakeLnInclude src/OSspecific/POSIX
cd "$AMGX_LAB/project/plugin"
wmake libso

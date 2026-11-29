# Source this file; do not modify the installed OpenFOAM environment.
export AMGX_LAB=/opt/amgx-openfoam-lab
source "$AMGX_LAB/openfoam-1912.200626/etc/bashrc"
export FOAM_ETC=/usr/share/openfoam/etc
export AMGX_LAB_LIB="$AMGX_LAB/lib"
export LD_LIBRARY_PATH="$AMGX_LAB_LIB:/usr/lib:$LD_LIBRARY_PATH"
export PATH="/usr/bin:$PATH"
export AMGX_HOST=$(ip route | awk '/default/{print $3;exit}')

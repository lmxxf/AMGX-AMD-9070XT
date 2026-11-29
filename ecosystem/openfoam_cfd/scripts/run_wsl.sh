#!/bin/bash
set -o pipefail
source /opt/amgx-openfoam-lab/project/scripts/env.sh
set -e
python3 /opt/amgx-openfoam-lab/project/scripts/run_cases.py "$@"

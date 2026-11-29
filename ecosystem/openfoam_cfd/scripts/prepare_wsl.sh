#!/bin/bash
set -eo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y openfoam build-essential dpkg-dev python3-numpy
mkdir -p /opt/amgx-openfoam-lab/apt-lists/partial
cd /opt/amgx-openfoam-lab
# Ubuntu's binary package has no development headers or wmake. Fetch matching
# distro source without modifying system apt source configuration.
printf '%s\n' 'deb-src http://archive.ubuntu.com/ubuntu noble universe' > sources.list
apt-get -o Dir::Etc::sourcelist="$PWD/sources.list" -o Dir::Etc::sourceparts=- -o Dir::State::lists="$PWD/apt-lists" update
if [ ! -d openfoam-1912.200626 ]; then
  apt-get -o Dir::Etc::sourcelist="$PWD/sources.list" -o Dir::Etc::sourceparts=- -o Dir::State::lists="$PWD/apt-lists" source openfoam
fi

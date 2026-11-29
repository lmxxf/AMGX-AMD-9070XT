@echo off
setlocal
cd /d D:\AMGX-Lab\pyamgx-lab
if not exist temp mkdir temp
set "TEMP=D:\AMGX-Lab\pyamgx-lab\temp"
set "TMP=%TEMP%"
set "PIP_CACHE_DIR=D:\AMGX-Lab\pyamgx-lab\pip-cache"
call "D:\DLSSNR-Lab\build-tools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
if not exist .venv\Scripts\python.exe C:\Strata-Lab\Strata\.venv\Scripts\python.exe -m venv .venv
if errorlevel 1 exit /b 1
.venv\Scripts\python.exe -m pip install setuptools wheel cython==3.3.2 numpy==2.5.5 scipy==1.18.1 pytest==7.4.4
if errorlevel 1 exit /b 1
set "AMGX_DIR=D:\AMGX-Lab\source"
set "AMGX_BUILD_DIR=D:\AMGX-Lab\hip-build"
set "INCLUDE=D:\AMGX-Lab\source\include;%INCLUDE%"
set "LIB=D:\AMGX-Lab\hip-build;%LIB%"
.venv\Scripts\python.exe build_pyamgx.py --source pyamgx-src --amgx-root D:\AMGX-Lab\source --amgx-build D:\AMGX-Lab\hip-build --metadata windows_build_metadata.json %*

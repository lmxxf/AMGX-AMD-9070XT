@echo off
setlocal
call "D:\DLSSNR-Lab\build-tools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
set "ROCM=C:\Strata-Lab\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_devel"
set "PATH=%ROCM%\lib\llvm\bin;%PATH%"
cd /d D:\AMGX-Lab\openfoam-lab
clang++.exe -std=c++17 -O2 -D__HIP_PLATFORM_AMD__ -DWIN32 -DNOMINMAX -I"%ROCM%\include" -ID:\AMGX-Lab\source\include daemon\amgx_gpu_daemon.cpp D:\AMGX-Lab\hip-build\amgxsh.lib "%ROCM%\lib\amdhip64.lib" -lws2_32 -o amgx_gpu_daemon.exe
if errorlevel 1 exit /b 1
copy /y daemon\amgx.json amgx.json >nul

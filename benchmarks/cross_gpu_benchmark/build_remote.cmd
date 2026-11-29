@echo off
setlocal
call "D:\DLSSNR-Lab\build-tools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set "ROCM=C:\Strata-Lab\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_devel"
set "PATH=C:\Strata-Lab\Strata\.venv\Scripts;C:\Strata-Lab\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_devel\bin;C:\Strata-Lab\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_devel\lib\llvm\bin;%PATH%"
cd /d D:\AMGX-Lab\utest-lab
if errorlevel 1 exit /b 1
cmake -S source -B hip-build -G Ninja -DAMGX_BACKEND=HIP -DCMAKE_NO_MPI=ON -DCMAKE_BUILD_TYPE=Release -DAMGX_BUILD_SELF_CONTAINED_TESTS=ON -DCMAKE_C_COMPILER="%ROCM%/lib/llvm/bin/clang.exe" -DCMAKE_CXX_COMPILER="%ROCM%/lib/llvm/bin/clang++.exe" -DAMGX_ROCM_ROOT="%ROCM%"
if errorlevel 1 exit /b 1
cmake --build hip-build --parallel 10 --target amgxsh amgx_capi amgx_tests_launcher
exit /b %ERRORLEVEL%

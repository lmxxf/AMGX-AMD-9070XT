"""Retain Windows DLL-directory handles for the lifetime of the Python process."""
import os
_DLL_HANDLES = []

def activate():
    if os.name == 'nt':
        for path in [r'D:\AMGX-Lab\hip-build', r'C:\Strata-Lab\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_devel\bin']:
            _DLL_HANDLES.append(os.add_dll_directory(path))

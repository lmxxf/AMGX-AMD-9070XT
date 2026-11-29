#!/usr/bin/env python3
"""Query actual SDK LU workspace sizes with valid device matrices."""
import ctypes as C,json,os,pathlib
from run_benchmark import API
root=pathlib.Path(os.environ['ROCM']);api=API('D:/AMGX-Lab/utest-lab/hip-build/amgxsh.dll','hip');lib=C.CDLL(str(root/'bin/hipsolver.dll'))
P=C.c_void_p;I=C.c_int
lib.hipsolverDnCreate.argtypes=[C.POINTER(P)];lib.hipsolverDnCreate.restype=I
lib.hipsolverDnDestroy.argtypes=[P];lib.hipsolverDnDestroy.restype=I
api.runtime.hipMalloc.argtypes=[C.POINTER(P),C.c_size_t];api.runtime.hipMalloc.restype=I
api.runtime.hipFree.argtypes=[P];api.runtime.hipFree.restype=I
h=P();assert lib.hipsolverDnCreate(C.byref(h))==0
try:
 for scalar,width in [('S',4),('D',8)]:
  query=getattr(lib,'hipsolverDn'+scalar+'getrf_bufferSize');query.argtypes=[P,I,I,P,I,C.POINTER(I)];query.restype=I
  for n in [2,32,256]:
   a=P();assert api.runtime.hipMalloc(C.byref(a),n*n*width)==0
   try:
    work=I(-1);rc=query(h,n,n,a,n,C.byref(work));assert rc==0
    print(json.dumps({'scalar':scalar,'n':n,'workspace_elements':work.value}),flush=True)
   finally:assert api.runtime.hipFree(a)==0
finally:assert lib.hipsolverDnDestroy(h)==0;api.close()

"""Produce a byte-identical CSR/RHS archive for both machines."""
import argparse
import numpy as np
from demo_3d_anisotropic_heat import assemble
p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=80);p.add_argument('--output',default='heat80_system.npz')
a=p.parse_args();A,b,digest=assemble(a.n)
np.savez_compressed(a.output,data=A.data,indices=A.indices,indptr=A.indptr,b=b)
print(digest)

#!/usr/bin/env python3
"""Verify annihilation and unitarity of the complex GMRES rotation formula."""
import numpy as np
rng=np.random.default_rng(42);error=0.0
pairs=[(0j,0j),(0j,1+2j),(1-3j,0j),(1j,-1j)]
pairs += [(complex(*rng.normal(size=2)),complex(*rng.normal(size=2))) for _ in range(1000)]
for a,b in pairs:
    if abs(b)==0:c,s=1.,0j
    elif abs(a)==0:c,s=0.,np.conj(b)/abs(b)
    else:
        n=np.hypot(abs(a),abs(b));c=abs(a)/n;s=(a/abs(a))*np.conj(b)/n
    g=np.array([[c,s],[-np.conj(s),c]]);v=g@np.array([a,b])
    error=max(error,abs(v[1]),float(np.max(np.abs(g.conj().T@g-np.eye(2)))))
assert error<1e-14,error
print(f'{len(pairs)} complex rotations: maximum annihilation/unitarity error {error:.3g}')

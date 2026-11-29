#!/usr/bin/env python3
"""7-point Dirichlet Laplacian, x-fastest interior indexing, unit RHS.
32^3: 32768 rows, 223232 entries; ASCII matrix < 5 MB.
"""
import argparse
from pathlib import Path

def generate(n, path):
    count = 7*n**3 - 6*n*n
    with Path(path).open('w') as f:
        f.write(f'%%MatrixMarket matrix coordinate real general\n% deterministic 3D Dirichlet Poisson; RHS defaults to ones in AMGX\n{n**3} {n**3} {count}\n')
        for z in range(n):
            for y in range(n):
                for x in range(n):
                    i = x + n*(y+n*z)
                    row = [(i, 6)]
                    for c, step in ((x,1),(y,n),(z,n*n)):
                        if c > 0: row.append((i-step,-1))
                        if c+1 < n: row.append((i+step,-1))
                    for j,v in sorted(row): f.write(f'{i+1} {j+1} {v}\n')

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('output'); p.add_argument('--n',type=int,default=32)
    a=p.parse_args(); generate(a.n,a.output)

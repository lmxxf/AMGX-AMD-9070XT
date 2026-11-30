#!/usr/bin/env python3
"""Read and compare every internal finite-volume unknown, without gauge shifting."""
import hashlib,re
import numpy as np

def field(path,components,n):
    text=path.read_text()
    match=re.search(r'internalField\s+nonuniform\s+List<\w+>\s+(\d+)\s*\((.*?)\)\s*;',text,re.S)
    if match:
        count=int(match.group(1));values=np.fromstring(match.group(2).replace('(',' ').replace(')',' '),sep=' ')
        if count!=n or values.size!=n*components:raise ValueError('Field dimensions mismatch: '+str(path))
        values=values.reshape(n,components)
    else:
        match=re.search(r'internalField\s+uniform\s+(.*?)\s*;',text,re.S)
        if not match:raise ValueError('No internalField: '+str(path))
        value=np.fromstring(match.group(1).replace('(',' ').replace(')',' '),sep=' ')
        if value.size!=components:raise ValueError('Uniform field dimensions mismatch')
        values=np.tile(value,(n,1))
    if not np.isfinite(values).all():raise ValueError('Nonfinite field: '+str(path))
    return values

def compare(cpu_path,gpu_path,components,n):
    cpu=field(cpu_path,components,n);gpu=field(gpu_path,components,n);delta=gpu-cpu
    denominator=float(np.linalg.norm(cpu));difference=float(np.linalg.norm(delta))
    if denominator==0 and difference!=0:raise ValueError('Cannot normalize error against zero CPU field')
    return {'cells_compared':n,'components':components,'relative_l2':difference/denominator if denominator else 0.0,
        'difference_l2':difference,'cpu_l2':denominator,'gpu_l2':float(np.linalg.norm(gpu)),
        'max_component_abs_error':float(np.abs(delta).max()),'max_cell_euclidean_error':float(np.linalg.norm(delta,axis=1).max()),
        'cpu_sha256_f64le':hashlib.sha256(cpu.astype('<f8').tobytes()).hexdigest(),
        'gpu_sha256_f64le':hashlib.sha256(gpu.astype('<f8').tobytes()).hexdigest(),
        'cpu_file_sha256':hashlib.sha256(cpu_path.read_bytes()).hexdigest(),
        'gpu_file_sha256':hashlib.sha256(gpu_path.read_bytes()).hexdigest(),
        'gauge_alignment_applied':False,'domain':'all internal cells; identical prescribed boundary conditions'}

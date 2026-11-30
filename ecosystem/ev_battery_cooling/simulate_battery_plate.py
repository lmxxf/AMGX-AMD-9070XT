#!/usr/bin/env python3
"""Conservative 3-D conjugate heat transport on a finite-volume cold plate.

All temperatures reported as cells are contact-face temperatures, not cell cores.
Pressure: impermeable solid mask + Darcy mobility; not Navier-Stokes turbulence.
Thermal: backward Euler, harmonic diffusion, conservative face-flux upwinding.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import warnings
import numpy as np
import scipy
from scipy import sparse, ndimage
from scipy.sparse.linalg import bicgstab, LinearOperator

HERE = Path(__file__).resolve().parent
T_IN = 25.0
LENGTHS = (0.420, 0.260, 0.016)
RHOCP_AL, K_AL = 2.43e6, 167.0
RHOCP_WATER, K_WATER = 4.18e6, 0.6
MASS_FLOW = 0.035  # kg/s, 2.1 L/min water; doubled at t=100 s
POWER = 1690.0


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def chinese_font(download=False):
    from matplotlib import font_manager, ft2font
    cached = Path(sys.prefix) / 'share/fonts/NotoSansCJKsc-Regular.otf'
    candidates = [cached]
    preferred = ('noto sans cjk', 'wenquanyi', 'simhei', 'microsoft yahei', 'source han')
    candidates += [Path(f.fname) for f in font_manager.fontManager.ttflist
                   if any(n in f.name.lower() for n in preferred)]
    candidates += [Path('/mnt/c/Windows/Fonts') / n for n in ('simhei.ttf', 'msyh.ttc')]
    for p in candidates:
        if p.is_file():
            face = ft2font.FT2Font(str(p))
            if all(face.get_char_index(ord(ch)) for ch in '新能源汽车电池蛇形流道温度压力异常守恒剖面'):
                font_manager.fontManager.addfont(str(p))
                return str(p)
    if download:
        import urllib.request
        cached.parent.mkdir(parents=True, exist_ok=True)
        url = ('https://raw.githubusercontent.com/notofonts/noto-cjk/main/'
               'Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf')
        tmp = cached.with_suffix('.download')
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(cached)
        return chinese_font(False)
    raise RuntimeError('没有完整中文字体；请先运行本目录 install_linux.sh。')


def geometry(nx=240, ny=150, nz=30):
    dx, dy, dz = np.array(LENGTHS) / (nx, ny, nz)
    x, y, z = [(np.arange(n) + .5) * h for n, h in zip((nx, ny, nz), (dx, dy, dz))]
    xx, yy = np.meshgrid(x, y)
    lane_y = .025 + .035 * np.arange(6)
    path = np.zeros((ny, nx), bool)
    for yc in lane_y:
        path |= (np.abs(yy - yc) <= .011) & (xx >= .040) & (xx <= .380)
    for i in range(5):
        xc = .380 if i % 2 == 0 else .040
        yc = (lane_y[i] + lane_y[i + 1]) / 2
        radius = np.hypot(xx - xc, yy - yc)
        half = xx >= xc if i % 2 == 0 else xx <= xc
        path |= half & (np.abs(radius - .0175) <= .011)
    path |= (xx <= .040) & (np.abs(yy - lane_y[0]) <= .011)
    # Six main traverses have the wrong endpoint parity for a right-top outlet.
    # An explicitly modelled top collector connects the last leg to that port.
    path |= (xx >= .028) & (xx <= .052) & (yy >= .190) & (yy <= .241)
    path |= (xx >= .040) & (np.abs(yy - .240) <= .011)
    layers = (z >= LENGTHS[2] * 8 / 30) & (z < LENGTHS[2] * 22 / 30)
    fluid = layers[:, None, None] & path[None, :, :]
    _, components = ndimage.label(fluid, ndimage.generate_binary_structure(3, 1))
    if components != 1:
        raise ValueError(f'流道不连通：{components} 个分量')
    ids = np.arange(nx * ny * nz, dtype=np.int32).reshape(nz, ny, nx)
    inlet = ids[:, :, 0][fluid[:, :, 0]]
    outlet = ids[:, :, -1][fluid[:, :, -1]]
    if not len(inlet) or not len(outlet):
        raise ValueError('缺少入口/出口控制面')
    labels = np.full((ny, nx), -1, dtype=np.int16)
    source = np.zeros(ids.size)
    rectangles = []
    for row in range(4):
        for col in range(6):
            cx, cy = (col + .5) * LENGTHS[0] / 6, (row + .5) * LENGTHS[1] / 4
            mask = (np.abs(xx - cx) <= .029) & (np.abs(yy - cy) <= .026)
            label = row * 6 + col
            labels[mask] = label
            watts = 195.0 if (row, col) == (1, 3) else 65.0
            source[ids[-1][mask]] = watts / np.count_nonzero(mask)
            rectangles.append((cx - .029, cy - .026, .058, .052, label, watts))
    assert abs(source.sum() - POWER) < 1e-9
    k = np.where(fluid, K_WATER, K_AL)
    rho_cp = np.where(fluid, RHOCP_WATER, RHOCP_AL)
    volume = dx * dy * dz
    faces = []
    for axis, h, area in ((2, dx, dy * dz), (1, dy, dx * dz), (0, dz, dx * dy)):
        lo, hi = [slice(None)] * 3, [slice(None)] * 3
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        lo, hi = tuple(lo), tuple(hi)
        ka, kb = k[lo], k[hi]
        conductance = (2 * ka * kb / (ka + kb)) * area / h
        faces.append({'axis': axis, 'lo': lo, 'hi': hi, 'u': ids[lo].ravel(),
                      'v': ids[hi].ravel(), 'g': conductance.ravel(),
                      'area': area, 'h': h, 'shape': conductance.shape})
    return dict(nx=nx, ny=ny, nz=nz, shape=ids.shape, n=ids.size, ids=ids,
                x=x, y=y, z=z, dx=dx, dy=dy, dz=dz, volume=volume,
                fluid=fluid, layers=layers, inlet=inlet, outlet=outlet,
                rho_cp=rho_cp, capacity=rho_cp.ravel() * volume,
                labels=labels, source=source, rectangles=rectangles,
                faces=faces, k=k)


def csr_from_faces(g, diagonal, upper, lower):
    rows = [g['ids'].ravel()]
    cols = [g['ids'].ravel()]
    vals = [diagonal]
    for face, ab, ba in zip(g['faces'], upper, lower):
        rows.extend((face['u'], face['v']))
        cols.extend((face['v'], face['u']))
        vals.extend((ab, ba))
    A = sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(g['n'], g['n'])).tocsr()
    A.sort_indices()
    assert A.dtype == np.float64 and A.indices.dtype == np.int32 and A.indptr.dtype == np.int32
    return A


def pressure_system(g):
    height = np.count_nonzero(g['layers']) * g['dz']
    # Rectangular-channel viscous mobility with a resolved height profile.
    s = (g['z'] - (g['z'][g['layers']][0] - g['dz'] / 2)) / height
    profile = np.maximum(6 * s * (1 - s), 0)
    mobility = (height**2 / (12 * .001)) * profile[:, None, None] * g['fluid']
    diagonal = np.zeros(g['shape'])
    coefficients = []
    for f in g['faces']:
        a, b = mobility[f['lo']], mobility[f['hi']]
        conductance = np.divide(2 * a * b, a + b, out=np.zeros_like(a), where=(a + b) > 0)
        conductance *= f['area'] / f['h']
        diagonal[f['lo']] += conductance
        diagonal[f['hi']] += conductance
        coefficients.append(conductance.ravel())
    flat_mobility = mobility.ravel()
    out_g = flat_mobility[g['outlet']] * g['dy'] * g['dz'] / (g['dx'] / 2)
    diagonal.ravel()[g['outlet']] += out_g
    diagonal[~g['fluid']] = 1.0
    rhs = np.zeros(g['n'])
    total_q = MASS_FLOW / 1000.0
    # Uniform prescribed face flux; pressure redistributes it in all three axes.
    in_q = np.full(len(g['inlet']), total_q / len(g['inlet']))
    rhs[g['inlet']] = in_q
    A = csr_from_faces(g, diagonal.ravel(), [-c for c in coefficients], [-c for c in coefficients])
    A.eliminate_zeros()
    # Symmetric diagonal scaling preserves SPD, including constrained solid rows.
    scale = 1 / np.sqrt(A.diagonal())
    scaled = sparse.diags(scale) @ A @ sparse.diags(scale)
    scaled.sort_indices()
    in_g = flat_mobility[g['inlet']] * g['dy'] * g['dz'] / (g['dx'] / 2)
    return scaled.tocsr(), rhs * scale, scale, coefficients, in_q, out_g, in_g


class GpuRuntime:
    def __init__(self):
        maps = Path('/proc/self/maps').read_text()
        paths = list(dict.fromkeys(l.split()[-1] for l in maps.splitlines()
                                   if 'libamdhip64.so' in l and l.split()[-1].startswith('/')))
        if len(paths) != 1:
            raise RuntimeError(f'必须实际加载一个 HIP runtime，当前为 {paths}')
        self.path = paths[0]
        self.lib = C.CDLL(self.path)
        def bind(name, args):
            f = getattr(self.lib, name); f.argtypes = args; f.restype = C.c_int
            return f
        self.sync_fn = bind('hipDeviceSynchronize', [])
        self.create = bind('hipEventCreate', [C.POINTER(C.c_void_p)])
        self.record = bind('hipEventRecord', [C.c_void_p, C.c_void_p])
        self.wait = bind('hipEventSynchronize', [C.c_void_p])
        self.elapsed = bind('hipEventElapsedTime', [C.POINTER(C.c_float), C.c_void_p, C.c_void_p])
        self.destroy = bind('hipEventDestroy', [C.c_void_p])
        self.events = [C.c_void_p(), C.c_void_p()]
        for e in self.events:self.check(self.create(C.byref(e)))
    @staticmethod
    def check(rc):
        if rc:raise RuntimeError(f'HIP API 失败，状态 {rc}')
    def sync(self):self.check(self.sync_fn())
    def timed(self, call):
        self.sync(); self.check(self.record(self.events[0], None)); start = time.perf_counter()
        call()
        self.check(self.record(self.events[1], None)); self.check(self.wait(self.events[1])); self.sync()
        wall = time.perf_counter() - start
        elapsed = C.c_float(); self.check(self.elapsed(C.byref(elapsed), *self.events))
        return wall, elapsed.value / 1000
    def close(self):
        for e in self.events:self.check(self.destroy(e))


def config(kind, rtol, thermal_algorithm='CLASSICAL'):
    if kind == 'pressure':
        return {'config_version': 2, 'determinism_flag': 1, 'solver': {
            'solver': 'PCG', 'max_iters': 2500, 'tolerance': rtol, 'norm': 'L2',
            'convergence': 'RELATIVE_INI', 'monitor_residual': 1, 'store_res_history': 1,
            'print_solve_stats': 0, 'preconditioner': {'solver': 'AMG',
                'algorithm': 'CLASSICAL', 'selector': 'PMIS', 'interpolator': 'D2',
                'smoother': 'BLOCK_JACOBI', 'presweeps': 2, 'postsweeps': 2,
                'relaxation_factor': .75, 'max_iters': 1, 'max_levels': 12,
                'min_coarse_rows': 32, 'coarse_solver': 'NOSOLVER', 'cycle': 'V'}}}
    cfg = {'config_version': 2, 'determinism_flag': 1, 'solver': {
        'solver': 'FGMRES', 'gmres_n_restart': 30, 'max_iters': 500,
        'tolerance': rtol, 'norm': 'L2', 'convergence': 'RELATIVE_INI',
        'monitor_residual': 1, 'store_res_history': 1, 'print_solve_stats': 0,
        'preconditioner': {'solver': 'AMG', 'algorithm': 'CLASSICAL', 'selector': 'PMIS',
            'interpolator': 'D2', 'smoother': 'MULTICOLOR_GS', 'presweeps': 1,
            'postsweeps': 1, 'max_iters': 1, 'max_levels': 12, 'min_coarse_rows': 32,
            'coarse_solver': 'DENSE_LU_SOLVER', 'cycle': 'V'}}}
    if thermal_algorithm == 'AGGREGATION':
        cfg['solver']['preconditioner'].update(algorithm='AGGREGATION', selector='SIZE_2',
            smoother='MULTICOLOR_DILU', presweeps=0, postsweeps=2)
    elif thermal_algorithm == 'DENSE_1024':
        cfg['solver']['preconditioner'].update(algorithm='CLASSICAL', selector='PMIS',
            aggressive_levels=1, interp_max_elements=2, smoother='JACOBI_L1',
            presweeps=2, postsweeps=2, coarse_solver='DENSE_LU_SOLVER',
            max_levels=20, min_coarse_rows=1024)
    return cfg


class AmgxSystem:
    def __init__(self, pyamgx, runtime, A, cfg):
        self.runtime, self.objects = runtime, []
        self.rtol = cfg['solver']['tolerance']
        self.verification_matrix = A.astype(np.longdouble) if cfg['solver']['solver'] == 'PCG' else None
        def own(obj):self.objects.append(obj);return obj
        try:
            self.cfg = own(pyamgx.Config().create(json.dumps(cfg)))
            self.resources = own(pyamgx.Resources().create_simple(self.cfg))
            self.matrix = own(pyamgx.Matrix().create(self.resources, mode='dDDI'))
            self.b = own(pyamgx.Vector().create(self.resources, mode='dDDI'))
            self.x = own(pyamgx.Vector().create(self.resources, mode='dDDI'))
            self.solver = own(pyamgx.Solver().create(self.resources, self.cfg))
            self.matrix.upload_CSR(A)
            self.b.upload(np.zeros(A.shape[0]));self.x.upload(np.zeros(A.shape[0]))
            self.runtime.sync();t = time.perf_counter();self.solver.setup(self.matrix);self.runtime.sync()
            self.setup_s = time.perf_counter() - t
        except BaseException:
            self.close();raise
    def replace(self, A):
        self.runtime.sync();t = time.perf_counter()
        self.matrix.replace_coefficients(A.data)
        # This upstream pyamgx exposes setup but not AMGX_solver_resetup.
        self.solver.setup(self.matrix);self.runtime.sync()
        self.setup_s = time.perf_counter() - t
        return self.setup_s
    def solve(self, A, rhs, initial):
        # Independently recomputed residuals can expose Krylov recurrence drift.
        # Correct the actual defect on the GPU; never accept the API flag alone.
        solution = np.ascontiguousarray(initial).copy()
        target = rhs.copy()
        wall = event = 0.0
        iterations = []
        norm_rhs = max(np.linalg.norm(rhs), 1e-300)
        for attempt in range(3):
            self.b.upload(np.ascontiguousarray(target))
            self.x.upload(solution if attempt == 0 else np.zeros_like(rhs))
            call_wall, call_event = self.runtime.timed(
                lambda: self.solver.solve(self.b, self.x, zero_initial_guess=False))
            wall += call_wall; event += call_event
            iterations.append(int(self.solver.iterations_number))
            if self.solver.status != 'success':
                raise RuntimeError(f'AMGX 未收敛：{self.solver.status}，迭代 {iterations[-1]}')
            update = self.x.download()
            solution = update if attempt == 0 else solution + update
            if self.verification_matrix is not None:
                precise_defect = rhs.astype(np.longdouble) - self.verification_matrix @ solution.astype(np.longdouble)
                residual = float(np.linalg.norm(precise_defect) / norm_rhs)
                defect = np.asarray(precise_defect, dtype=np.float64)
            else:
                defect = rhs - A @ solution
                residual = float(np.linalg.norm(defect) / norm_rhs)
            if not np.isfinite(solution).all():
                raise RuntimeError('AMGX 返回非有限解')
            if residual <= max(5*self.rtol, 1e-11):
                return solution, {'wall_seconds': wall, 'event_seconds': event,
                                  'iterations': sum(iterations), 'iterations_per_call': iterations,
                                  'refinement_solves': attempt,
                                  'residual_accumulation': 'longdouble' if self.verification_matrix is not None else 'float64',
                                  'true_relative_residual': residual, 'status': self.solver.status}
            target = defect
        raise RuntimeError(f'GPU 残差修正后独立真残差仍失败：{residual:.3e}')
    def close(self):
        for obj in reversed(self.objects):obj.destroy()
        self.objects = []


def flow_field(g, pressure, coefficients, in_q, out_g):
    p = pressure.reshape(g['shape'])
    divergence = np.zeros(g['n']);velocity = [np.zeros(g['shape']) for _ in range(3)]
    for f, conductance in zip(g['faces'], coefficients):
        flow = conductance * (pressure[f['u']] - pressure[f['v']])
        f['flow'] = flow
        np.add.at(divergence, f['u'], flow);np.add.at(divergence, f['v'], -flow)
        component = {2: 0, 1: 1, 0: 2}[f['axis']]
        velocity[component][f['lo']] += (.5 * flow / f['area']).reshape(f['shape'])
        velocity[component][f['hi']] += (.5 * flow / f['area']).reshape(f['shape'])
    out_q = out_g * pressure[g['outlet']]
    divergence[g['inlet']] -= in_q;divergence[g['outlet']] += out_q
    velocity[0].ravel()[g['inlet']] += .5 * in_q / (g['dy'] * g['dz'])
    velocity[0].ravel()[g['outlet']] += .5 * out_q / (g['dy'] * g['dz'])
    imbalance = abs(out_q.sum() - in_q.sum()) / in_q.sum()
    local = float(np.linalg.norm(divergence[g['fluid'].ravel()]) / np.linalg.norm(in_q))
    if imbalance > 1e-7 or local > 2e-7 or np.min(out_q) < -1e-14:
        raise RuntimeError(f'质量守恒失败：全局 {imbalance:.3e}，局部 {local:.3e}')
    return out_q, velocity, {'inlet_m3_s': float(in_q.sum()), 'outlet_m3_s': float(out_q.sum()),
                            'relative_global_mass_imbalance': float(imbalance),
                            'relative_local_divergence_l2': local,
                            'max_cell_volume_imbalance_m3_s': float(np.abs(divergence).max())}


def energy_system(g, dt, pump_factor):
    mass = g['capacity'] / dt
    diagonal = mass.reshape(g['shape']).copy()
    upper, lower = [], []
    for f in g['faces']:
        transport = RHOCP_WATER * pump_factor * f['flow']
        plus, minus = np.maximum(transport, 0), np.maximum(-transport, 0)
        diagonal[f['lo']] += (f['g'] + plus).reshape(f['shape'])
        diagonal[f['hi']] += (f['g'] + minus).reshape(f['shape'])
        upper.append(-f['g'] - minus);lower.append(-f['g'] - plus)
    diagonal.ravel()[g['outlet']] += RHOCP_WATER * pump_factor * g['out_q']
    A = csr_from_faces(g, diagonal.ravel(), upper, lower)
    expected = 7 * g['n'] - 2 * (g['nx'] * g['ny'] + g['nx'] * g['nz'] + g['ny'] * g['nz'])
    assert A.nnz == expected and np.all(A.diagonal() > 0)
    return A, mass


class CpuDeadline(Exception):pass


def cpu_one_step(A, b, reference, rtol, budget):
    start = time.perf_counter();counter = 0;last = [np.zeros_like(b)]
    # Cache the diagonal, rather than rebuilding it at every Krylov operation.
    invdiag = 1 / A.diagonal();M = LinearOperator(A.shape, matvec=lambda v: invdiag * v, dtype=np.float64)
    def callback(x):
        nonlocal counter
        counter += 1
        if time.perf_counter() - start > budget:
            last[0] = x.copy();raise CpuDeadline()
    try:
        x, info = bicgstab(A, b, x0=np.zeros_like(b), rtol=rtol, atol=0., maxiter=2000, M=M, callback=callback)
        status = 'converged' if info == 0 else 'iteration_limit' if info > 0 else 'breakdown'
    except CpuDeadline:
        x, info, status = last[0], None, 'time_budget_exceeded'
    elapsed = time.perf_counter() - start
    residual = float(np.linalg.norm(A @ x - b) / np.linalg.norm(b))
    if status == 'converged' and residual > max(5*rtol,1e-11):raise RuntimeError('SciPy 声称收敛，但独立残差不合格')
    return {'method': 'SciPy BiCGSTAB + Jacobi', 'threads': 1, 'seconds': elapsed,
            'budget_seconds': budget, 'status': status, 'info': info, 'iterations': counter,
            'true_relative_residual': residual,
            'relative_l2_difference_to_gpu': float(np.linalg.norm(x-reference)/np.linalg.norm(reference)),
            'extrapolated_40_steps_seconds': elapsed * 40 if status == 'converged' else None,
            'extrapolation_note': '单步时间乘40，仅为线性估算，不是40步CPU实测'}


def dashboard(g, p, velocities, wet, dry, result, temperature, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, patches
    font = chinese_font(download=True)
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=font).get_name(),
                         'axes.unicode_minus': False, 'font.size': 10,
                         'axes.titleweight': 'bold', 'axes.titlesize': 13})
    warnings.filterwarnings('error', message='Glyph .* missing from font')
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=160)
    fig.patch.set_facecolor('#edf2f7')
    fig.subplots_adjust(left=.065, right=.94, bottom=.22, top=.865, hspace=.42, wspace=.23)
    fig.suptitle('新能源汽车快充液冷板 · 三维热流联合仿真', x=.05, y=.97, ha='left', fontsize=23, color='#10283f', weight='bold')
    fig.text(.05,.93, f"420 × 260 × 16 mm  |  {g['nx']} × {g['ny']} × {g['nz']} 控制体  |  FP64 dDDI  |  24 颗热源 / 1690 W", color='#456078', fontsize=11)
    x, y, z = g['x']*1000, g['y']*1000, g['z']*1000
    mid = int(np.flatnonzero(g['layers'])[len(np.flatnonzero(g['layers']))//2])
    extent = (0,420,0,260)
    for ax in axes.ravel():
        ax.set_facecolor('white')
        for spine in ax.spines.values():spine.set_color('#cbd5e1')
    ax=axes[0,0]
    im=ax.imshow(np.where(g['fluid'][mid],p.reshape(g['shape'])[mid],np.nan),origin='lower',extent=extent,cmap='viridis',aspect='equal')
    ax.contour(x,y,g['fluid'][mid],levels=[.5],colors='#334155',linewidths=.6)
    ux,uy,_=velocities;skip=7 if g['nx']>=200 else 3
    yy,xx=np.meshgrid(y[::skip],x[::skip],indexing='ij')
    u=np.where(g['fluid'][mid,::skip,::skip],ux[mid,::skip,::skip],np.nan)
    vv=np.where(g['fluid'][mid,::skip,::skip],uy[mid,::skip,::skip],np.nan)
    ax.quiver(xx,yy,u,vv,color='white',scale_units='xy',angles='xy',scale=.02,width=.003)
    ax.add_patch(patches.Rectangle((0,0),420,260,fill=False,color='#1e293b',lw=1.5))
    ax.annotate('IN (25°C)',xy=(1,25),xytext=(35,5),arrowprops={'arrowstyle':'->','color':'#0284c7'},color='#0369a1',weight='bold')
    ax.annotate('OUT',xy=(419,240),xytext=(355,262),arrowprops={'arrowstyle':'->','color':'#d97706'},color='#b45309',weight='bold')
    ax.annotate('内弯加速',xy=(389,112.5),xytext=(280,100),color='#334155',arrowprops={'arrowstyle':'->','color':'#334155'},fontsize=9)
    ax.annotate('外弯低速带',xy=(405,112.5),xytext=(300,75),color='#334155',arrowprops={'arrowstyle':'->','color':'#334155'},fontsize=9)
    ax.set(xlabel='x / mm',ylabel='y / mm',title='A  基准流量压力势与中截面速度方向',ylim=(-12,276))
    fig.colorbar(im,ax=ax,pad=.02,fraction=.04,label='压力势 / Pa')
    ax=axes[0,1];top=temperature.reshape(g['shape'])[-1]+T_IN
    image=ax.imshow(top,origin='lower',extent=extent,cmap='inferno',vmin=T_IN,vmax=float(top.max())+.2,aspect='equal')
    for a,b,w,h,label,power in g['rectangles']:
        abnormal=power>65
        ax.add_patch(patches.Rectangle((a*1000,b*1000),w*1000,h*1000,fill=False,
                     edgecolor='#67e8f9' if abnormal else '#d1d5db',ls='--',lw=1.7 if abnormal else .65))
        ax.text((a+w/2)*1000,(b+h/2)*1000,f'{label+1:02d}'+('*' if abnormal else ''),color='white',ha='center',va='center',fontsize=8)
    peak=np.unravel_index(np.argmax(np.where(g['labels']>=0,top,-np.inf)),top.shape)
    ax.plot(x[peak[1]],y[peak[0]],'*',color='#67e8f9',ms=11)
    ax.annotate(f"Tmax = {top[peak]:.2f}°C",xy=(x[peak[1]],y[peak[0]]),xytext=(245,265),
                color='#7f1d1d',arrowprops={'arrowstyle':'->','color':'#7f1d1d'},fontsize=10,weight='bold')
    ax.text(6,5,'10号异常热源 195 W；其余23颗各65 W',color='white',fontsize=8,bbox={'facecolor':'black','alpha':.5,'pad':3})
    ax.set(xlabel='x / mm',ylabel='y / mm',title='B  200 s 顶面电芯接触温度热像',ylim=(0,280))
    fig.colorbar(image,ax=ax,pad=.02,fraction=.04,label='温度 / °C')
    ax=axes[1,0]
    ax.plot([0]+[r['time_s'] for r in dry],[25]+[r['max_cell_contact_c'] for r in dry],'--',color='#dc2626',lw=2,label='停泵滞水 / 无流动冷却')
    ax.plot([0]+[r['time_s'] for r in wet],[25]+[r['max_cell_contact_c'] for r in wet],color='#0284c7',lw=2.2,label='AMGX 蛇形水冷')
    ax.plot([0]+[r['time_s'] for r in wet],[25]+[r['outlet_c'] for r in wet],color='#059669',lw=1.8,label='冷却液出口')
    ax.axvline(100,color='#64748b',ls=':',lw=1.2);ax.text(102,29,'100 s 泵速 2×',fontsize=9,color='#475569',rotation=90,va='bottom')
    ax.axhline(90,color='#dc2626',alpha=.35,ls=':');ax.text(3,91,'90°C 示意警戒线（非热失控判据）',fontsize=8,color='#b91c1c')
    ax.set(xlim=(0,200),xlabel='物理时间 / s',ylabel='温度 / °C',title='C  快充 200 s：冷却收益与停泵对照')
    ax.grid(alpha=.2);ax.legend(loc='upper left',fontsize=8)
    ax=axes[1,1];iy=int(np.argmin(np.abs(g['y']-.0975)))
    section=temperature.reshape(g['shape'])[:,iy,:]+25
    image=ax.imshow(section,origin='lower',extent=(0,420,0,16),cmap='turbo',aspect='auto',vmin=25,vmax=float(top.max())+.2)
    ax.contour(x,z,g['fluid'][:,iy,:],levels=[.5],colors='white',linewidths=.85,linestyles='--')
    ax.annotate('195 W 热源向下导热',xy=(245,13.5),xytext=(160,17.5),color='#7f1d1d',arrowprops={'arrowstyle':'->','color':'#7f1d1d'},fontsize=9)
    ax.text(10,7.8,'流动水吸热核心',color='white',fontsize=8)
    ax.set(xlabel='x / mm',ylabel='厚度 z / mm',title=f'D  异常电芯纵剖面（y={g["y"][iy]*1000:.1f} mm，厚度放大）',ylim=(0,18.5))
    fig.colorbar(image,ax=ax,pad=.02,fraction=.04,label='温度 / °C')
    card=patches.FancyBboxPatch((.045,.035),.91,.115,transform=fig.transFigure,boxstyle='round,pad=0.012',facecolor='#10283f',edgecolor='none');fig.add_artist(card)
    cpu=result['cpu'];ratio=result['comparison']['cpu_to_gpu_first_step_speedup']
    vals=[('离散规模',f"{g['n']:,} CV",f"{result['thermal_nnz']:,} 非零元"),
          ('GPU 单步求解',f"{1000*result['comparison']['gpu_first_step_seconds']:.1f} ms",f"共{result['timing']['all_solve_wall_seconds']:.2f}s / {result['timing']['solve_count']}次"),
          ('单核 SciPy 一步',f"{cpu['seconds']:.2f} s",'已收敛' if cpu['status']=='converged' else '预算内未收敛'),
          ('同精度单步比',f'{ratio:.1f}×' if ratio is not None else '不可比','GPU / CPU 同矩阵同右端' if ratio is not None else 'CPU 未达到同精度'),
          ('能量收支误差',f"{result['validation']['max_step_energy_relative_error']:.2e}",'输入 = 储热 + 出口焓流')]
    for i,(label,value,detail) in enumerate(vals):
        px=.065+i*.18;fig.text(px,.125,label,color='#94b7ce',fontsize=9);fig.text(px,.092,value,color='white',fontsize=15,weight='bold');fig.text(px,.061,detail,color='#b7ccdd',fontsize=8)
    fig.text(.05,.164,'模型：三维守恒 Darcy 势流 + 隐式迎风热输运；报告接触面温度，不是电芯内部温度。',color='#52697e',fontsize=9)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=160,facecolor=fig.get_facecolor());plt.close(fig)
    return font


def run(args):
    nx,ny,nz=(80,50,10) if args.fast else (240,150,30)
    steps=8 if args.fast else 40;dry_steps=8 if args.fast else 20
    dt=200/steps;dry_dt=200/dry_steps
    output=Path(args.output_dir) if args.output_dir else HERE/'results'
    json_path=Path(args.json_output) if args.json_output else HERE/'battery_cooling_results.json'
    output.mkdir(parents=True,exist_ok=True);json_path.parent.mkdir(parents=True,exist_ok=True)
    expected_library=Path(os.environ.get('AMGX_DIR',str(HERE.parents[1]/'build-hip/install')))/'lib/libamgxsh.so'
    before_hash=digest(expected_library)
    import pyamgx
    linked=Path('/proc/self/maps').read_text()
    libs=list(dict.fromkeys(line.split()[-1] for line in linked.splitlines() if 'libamgxsh.so' in line and line.split()[-1].startswith('/')))
    if len(libs)!=1 or Path(libs[0]).resolve()!=expected_library.resolve():
        raise RuntimeError(f'实际加载 AMGX 与指定只读库不一致：{libs} / {expected_library}')
    runtime=GpuRuntime();pyamgx.initialize()
    result={'schema_version':1,'script_sha256':digest(__file__),'demo':'EV battery serpentine cold plate / 3-D FVM',
            'platform':platform.platform(),'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,
            'grid':[nx,ny,nz],'control_volumes':nx*ny*nz,'fast_debug':args.fast,
            'mode':'dDDI','library':str(expected_library),'library_sha256_before':before_hash,
            'hip_runtime':runtime.path,'wet_steps':steps,'dry_steps':dry_steps,'dt_s':dt,'dry_dt_s':dry_dt,
            'size_m':list(LENGTHS),'total_source_w':POWER,'base_mass_flow_kg_s':MASS_FLOW,
            'pump_switch_s':100,'pump_multiplier':2,'ambient_initial_inlet_c':25.,
            'model':{'flow':'3-D conservative Darcy potential; impermeable solid mask',
                     'thermal':'backward Euler + harmonic diffusion + conservative first-order upwind',
                     'dry':'stagnant water, same grid/materials, zero advective and port heat flux',
                     'outer_thermal_boundary':'adiabatic except prescribed cell flux and advective ports',
                     'temperature_observable':'plate top contact face under 24 ideal imposed heat flux patches',
                     'pressure_solid_rows':'exact zero constraint, no artificial solid flow',
                     'channel':'6 main traverses + 5 semicircular bends + explicitly resolved top outlet collector',
                     'limitations':'No turbulent separation, boiling, cell heat capacity or electrochemical runaway model'},
            'amgx_configs':{'pressure':config('pressure',1e-11),'thermal':config('thermal',args.rtol,args.thermal_amg)},
            'setup_operations':[],'wet_history':[],'dry_history':[]}
    systems=[];start=time.perf_counter()
    try:
        print(f'\n[1/5] 构造三维网格 {nx}×{ny}×{nz} = {nx*ny*nz:,} 控制体；双精度 FP64',flush=True)
        g=geometry(nx,ny,nz)
        result['fluid_control_volumes']=int(g['fluid'].sum())
        result['channel_z_indices']=np.flatnonzero(g['layers']).tolist()
        result['cell_sources']=[{'row':i//6,'col':i%6,'watts':195 if i==9 else 65} for i in range(24)]
        P,pb,scale,coefficients,in_q,out_g,in_g=pressure_system(g)
        result['pressure_rows']=P.shape[0];result['pressure_nnz']=P.nnz
        print(f'[2/5] GPU 压力势：{P.shape[0]:,} 行 / {P.nnz:,} nnz；流道连通，固体零通量',flush=True)
        pressure_solver=AmgxSystem(pyamgx,runtime,P,result['amgx_configs']['pressure']);systems.append(pressure_solver)
        result['setup_operations'].append({'phase':'pressure','operation':'setup','seconds':pressure_solver.setup_s})
        scaled_p,pstats=pressure_solver.solve(P,pb,np.zeros_like(pb));p=scale*scaled_p
        out_q,velocity,mass_check=flow_field(g,p,coefficients,in_q,out_g);g['out_q']=out_q
        result['pressure_solve']=pstats;result['mass_conservation']=mass_check
        result['inlet_pressure_potential_pa']=float(np.average(p[g['inlet']]+in_q/in_g,weights=in_q))
        result['max_channel_speed_m_s']=float(np.sqrt(sum(a*a for a in velocity))[g['fluid']].max())
        pressure_solver.close();systems.remove(pressure_solver)
        del P,pb,scale,scaled_p,coefficients
        print(f"      质量误差 {mass_check['relative_global_mass_imbalance']:.2e}，局部散度 {mass_check['relative_local_divergence_l2']:.2e}",flush=True)
        print('[3/5] 装配百万行非对称热方程，复用 AMG；100 s 提速时二次 setup',flush=True)
        A,mass=energy_system(g,dt,1.)
        result['thermal_nnz']=A.nnz;result['thermal_rows']=A.shape[0]
        result['thermal_csr_bytes']=A.data.nbytes+A.indices.nbytes+A.indptr.nbytes
        result['nonsymmetry_max_abs']=float(abs(A-A.T).max())
        first_A=A;first_b=g['source'].copy();first_x=None
        thermal=AmgxSystem(pyamgx,runtime,A,result['amgx_configs']['thermal']);systems.append(thermal)
        result['setup_operations'].append({'phase':'wet_base','operation':'setup','seconds':thermal.setup_s})
        state=np.zeros(g['n']);factor=1.;wet_energy_out=0.;top_ids=g['ids'][-1][g['labels']>=0]
        for step in range(1,steps+1):
            old_time=(step-1)*dt
            if old_time>=100 and factor==1:
                factor=2.;new_A,mass=energy_system(g,dt,factor)
                assert np.array_equal(A.indptr,new_A.indptr) and np.array_equal(A.indices,new_A.indices)
                A=new_A;setup=thermal.replace(A)
                result['setup_operations'].append({'phase':'pump_2x','operation':'replace_coefficients + setup (upstream pyamgx has no resetup)','seconds':setup})
                print('      >>> 100 s：水泵流量 2×，更新系数并重建 AMG 层级',flush=True)
            rhs=mass*state+g['source'];new,stats=thermal.solve(A,rhs,state)
            if step==1:first_x=new.copy()
            outlet=25+float(np.dot(out_q,new[g['outlet']])/out_q.sum())
            storage=float(np.dot(g['capacity'],new-state))
            cooling=float(RHOCP_WATER*factor*np.dot(out_q,new[g['outlet']]))
            balance=(POWER*dt-storage-cooling*dt)/(POWER*dt)
            if abs(balance)>2e-6:raise RuntimeError(f'能量守恒不合格：{balance:.3e}')
            wet_energy_out+=cooling*dt
            record=dict(stats,step=step,time_s=step*dt,pump_factor=factor,
                        max_cell_contact_c=25+float(new[top_ids].max()),outlet_c=outlet,
                        energy_relative_error=abs(balance),stored_delta_j=storage,removed_w=cooling)
            result['wet_history'].append(record);state=new
            bars=int(24*step/steps)
            print(f"水冷 [{'█'*bars}{'·'*(24-bars)}] {step:02d}/{steps}  t={step*dt:6.1f}s  电芯接触 Tmax={record['max_cell_contact_c']:6.2f}°C  出口={outlet:5.2f}°C  GPU={1000*stats['wall_seconds']:7.2f}ms",flush=True)
        final_temperature=state.copy()
        result['stored_wet_j']=float(np.dot(g['capacity'],state));result['removed_wet_j']=wet_energy_out
        result['wet_global_energy_relative_error']=abs(POWER*200-result['stored_wet_j']-wet_energy_out)/(POWER*200)
        print('[4/5] 同网格 GPU 停泵滞水对照，独立从25°C开始，模拟相同200 s',flush=True)
        dry_A,dry_mass=energy_system(g,dry_dt,0.)
        assert np.array_equal(A.indptr,dry_A.indptr) and np.array_equal(A.indices,dry_A.indices)
        setup=thermal.replace(dry_A);result['setup_operations'].append({'phase':'stagnant','operation':'replace_coefficients + setup','seconds':setup})
        state=np.zeros(g['n'])
        for step in range(1,dry_steps+1):
            new,stats=thermal.solve(dry_A,dry_mass*state+g['source'],state)
            storage=float(np.dot(g['capacity'],new-state));balance=abs(POWER*dry_dt-storage)/(POWER*dry_dt)
            if balance>2e-6:raise RuntimeError(f'停泵能量守恒不合格 {balance}')
            record=dict(stats,step=step,time_s=step*dry_dt,max_cell_contact_c=25+float(new[top_ids].max()),energy_relative_error=balance)
            result['dry_history'].append(record);state=new
            print(f"停泵 [{'█'*int(24*step/dry_steps):·<24}] {step:02d}/{dry_steps}  t={step*dry_dt:6.1f}s  电芯接触 Tmax={record['max_cell_contact_c']:6.2f}°C  出口=封闭  GPU={1000*stats['wall_seconds']:7.2f}ms",flush=True)
        thermal.close();systems.remove(thermal)
        result['stored_dry_j']=float(np.dot(g['capacity'],state))
        result['dry_global_energy_relative_error']=abs(POWER*200-result['stored_dry_j'])/(POWER*200)
        print('[5/5] 单核 SciPy 同矩阵、同右端一步实测；达到预算即明确报告未收敛',flush=True)
        result['cpu']=cpu_one_step(first_A,first_b,first_x,args.rtol,args.cpu_max_seconds)
        seq=[pstats]+result['wet_history']+result['dry_history']
        result['timing']={'all_solve_wall_seconds':sum(s['wall_seconds'] for s in seq),
                          'all_solve_event_seconds':sum(s['event_seconds'] for s in seq),
                          'solve_count':sum(1+s['refinement_solves'] for s in seq),'physical_system_solves':len(seq),'wet_solve_seconds':sum(s['wall_seconds'] for s in result['wet_history']),
                          'dry_solve_seconds':sum(s['wall_seconds'] for s in result['dry_history']),
                          'setup_seconds':sum(s['seconds'] for s in result['setup_operations']),
                          'note':'GPU solve wall is synchronized; event span is real stream timeline, including dispatch gaps; assembly/upload/download/CPU verification excluded'}
        result['comparison']={'gpu_first_step_seconds':result['wet_history'][0]['wall_seconds'],
                             'cpu_to_gpu_first_step_speedup':result['cpu']['seconds']/result['wet_history'][0]['wall_seconds'] if result['cpu']['status']=='converged' else None,
                             'time_ratio_if_cpu_budget_exceeded_not_same_accuracy':result['cpu']['seconds']/result['wet_history'][0]['wall_seconds'] if result['cpu']['status']!='converged' else None}
        result['validation']={'all_gpu_solves_success':True,'max_true_relative_residual':max(s['true_relative_residual'] for s in seq),
                              'max_step_energy_relative_error':max(r['energy_relative_error'] for r in result['wet_history']+result['dry_history']),
                              'mass_conservation_pass':True,'energy_conservation_pass':True}
        result['final']={'cooled_max_cell_contact_c':result['wet_history'][-1]['max_cell_contact_c'],
                         'stagnant_max_cell_contact_c':result['dry_history'][-1]['max_cell_contact_c'],
                         'outlet_c':result['wet_history'][-1]['outlet_c'],
                         'cooling_reduction_c':result['dry_history'][-1]['max_cell_contact_c']-result['wet_history'][-1]['max_cell_contact_c'],
                         'contact_below_80c':result['wet_history'][-1]['max_cell_contact_c']<80.,
                         'safety_note':'80°C is a demonstration contact-temperature threshold, not a certified cell safety or runaway criterion'}
        result['font']=dashboard(g,p,velocity,result['wet_history'],result['dry_history'],result,final_temperature,output/'ev_battery_cooling_dashboard.png')
        result['dashboard_png']=str(output/'ev_battery_cooling_dashboard.png')
        result['library_sha256_after']=digest(expected_library)
        if result['library_sha256_after']!=before_hash:raise RuntimeError('只读 AMGX 库哈希发生变化')
        result['elapsed_total_seconds']=time.perf_counter()-start
        result['validated']=True
        result['timing']['solve_time_in_requested_8_to_18_seconds']=8<=result['timing']['all_solve_wall_seconds']<=18
        json_path.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        print('\n================ 中文工程体检报告 ================')
        print(f"网格：{g['n']:,}；热矩阵非零元：{result['thermal_nnz']:,}；FP64 dDDI")
        print(f"200 s 接触面最高温：水冷 {result['final']['cooled_max_cell_contact_c']:.2f}°C / 停泵 {result['final']['stagnant_max_cell_contact_c']:.2f}°C；降低 {result['final']['cooling_reduction_c']:.2f}°C")
        print(f"AMGX真实同步求解：{result['timing']['all_solve_wall_seconds']:.3f}s；事件时段 {result['timing']['all_solve_event_seconds']:.3f}s；共 {result['timing']['solve_count']} 次（含残差修正）")
        print(f"能量收支误差：{result['validation']['max_step_energy_relative_error']:.3e}；质量误差：{mass_check['relative_global_mass_imbalance']:.3e}")
        print('80°C接触温度示意检查：'+('通过（不等于电芯安全认证）' if result['final']['contact_below_80c'] else '超限，需要提高散热能力'))
        print('SciPy：'+json.dumps(result['cpu'],ensure_ascii=False));print('看板：',result['dashboard_png']);print('JSON：',json_path,flush=True)
        return result
    except BaseException as error:
        result['validated']=False;result['error']=repr(error)
        json_path.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        raise
    finally:
        for system in reversed(systems):system.close()
        runtime.close();pyamgx.finalize()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fast',action='store_true',help='40000 CV / 8+8 时间步调试，不是百万级成绩')
    p.add_argument('--rtol',type=float,default=1e-10)
    p.add_argument('--thermal-amg',choices=['CLASSICAL','AGGREGATION','DENSE_1024'],default='DENSE_1024')
    p.add_argument('--cpu-max-seconds',type=float,default=12.)
    p.add_argument('--output-dir');p.add_argument('--json-output')
    args=p.parse_args()
    if not (0<args.rtol<=1e-8) or args.cpu_max_seconds<=0:p.error('rtol 必须在 (0,1e-8] 且 CPU预算>0')
    run(args)

if __name__=='__main__':main()

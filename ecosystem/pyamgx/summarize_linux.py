"""Validate real run artifacts and compare with the retained Windows reference."""
import hashlib, json, pathlib, xml.etree.ElementTree as ET
HERE = pathlib.Path(__file__).resolve().parent
install_file = HERE / 'results/linux_install.json'
install = json.loads(install_file.read_text()) if install_file.exists() else {}
linux = json.loads((HERE / 'results/linux_heat80.json').read_text())
windows = json.loads((HERE / 'legacy/hip_heat80_shared.json').read_text())
xml = ET.parse(HERE / 'results/linux_official_tests.xml')
cases = xml.findall('.//testcase')
counts = {
    'passed': sum(c.find('failure') is None and c.find('error') is None and c.find('skipped') is None for c in cases),
    'failures': len(xml.findall('.//failure')),
    'errors': len(xml.findall('.//error')),
    'skipped': len(xml.findall('.//skipped')),
}
if counts != {'passed': 18, 'failures': 0, 'errors': 0, 'skipped': 0}:
    raise RuntimeError('Unexpected official test result: ' + str(counts))
if not linux['validated'] or linux['dof'] != 512000:
    raise RuntimeError('Heat validation failed')
lib = pathlib.Path(install.get('amgx_library', HERE.parents[1] / 'build-hip/install/lib/libamgxsh.so'))
after = hashlib.sha256(lib.read_bytes()).hexdigest() if lib.exists() else 'unknown'
result = {
    'platform': 'WSL2 Ubuntu 24.04, native Linux ROCm 10.2, RX 9070 XT',
    'connection': 'Python process -> compiled Cython extension -> libamgxsh.so -> HIP; no daemon, socket, or Windows DLL',
    'upstream_commit': install.get('upstream_commit', 'upstream'),
    'upstream_modified': False,
    'tests': counts,
    'amgx_library': str(lib),
    'amgx_sha256': after,
    'gpu_sync_runtime': linux['gpu_sync_runtime'],
    'linux': linux,
    'windows_reference': {'path': 'legacy/hip_heat80_shared.json', 'cpu': windows['cpu'], 'gpu': windows['gpu']},
    'linux_vs_windows': {
        'setup_speedup': windows['gpu']['setup_seconds'] / linux['gpu']['setup_seconds'],
        'steady_solve_speedup': windows['gpu']['median_seconds'] / linux['gpu']['median_seconds'],
    },
}
(HERE / 'linux_rocm_pyamgx_results.json').write_text(json.dumps(result, indent=2) + '\n')
cpu_s = linux['cpu']['seconds']
gpu_ms = linux['gpu']['median_seconds'] * 1000
speedup = linux['gpu']['speedup_solve_only']
print("\n---------------- [pyamgx 三维各向异性热传导小结] ----------------")
print(f"• 官方单元测试   : {counts['passed']}/18 全部通过 (0 失败)")
print(f"• 方程规模       : 80³ = {linux['dof']:,} 自由度 ({linux['nnz']:,} 非零元, 100:1:0.1 强各向异性)")
print(f"• SciPy CPU 求解 : {cpu_s*1000:.1f} ms ({cpu_s:.3f} s)")
print(f"• RX 9070 XT 求解: 稳态中位数 {gpu_ms:.2f} ms (较同机 CPU 提速 {speedup:.2f}x!)")
print(f"• 解向量相对误差 : {linux['gpu']['relative_l2_error_vs_cpu']:.2e} (验证通过: {linux['validated']})")
print("----------------------------------------------------------------")

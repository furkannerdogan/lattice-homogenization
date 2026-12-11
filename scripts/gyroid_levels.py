"""Fixed gyroid levels c*(rho) and exact sheet areas -> lattice/data/gyroid_levels.json.

python scripts/gyroid_levels.py [--reuse DIR]      (needs gcc; about 6 min on two cores)

Method (scripts/gyroid_levels.c): on N^3 voxels of the unit cell, g is replaced by its first-order Taylor
expansion at the voxel centre; for that linear function the voxel fraction with g <= c and the area of
the plane g = c in the voxel are exact (CDF of a sum of three uniform variables). The result is smooth in
c and has error O(h^2): N = 400 and 800 are combined by Richardson extrapolation, and the difference to
the N = 200/400 extrapolation is stored as the error estimate.
vf(c) = F(c) - F(-c), A(c) = A_g(c) + A_g(-c) (two sheet faces); c*(rho) by cubic Hermite inversion of
vf with the exact slope dvf/dc.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
M = 6001                                           # c grid on [-1.5, 1.5], step 5e-4
RHO = np.round(np.arange(0.005, 0.9505, 0.001), 4)


def run(N, d):
    out = d / f'lin_{N}.bin'
    if not out.exists():
        exe = d / 'gylin'
        if not exe.exists():
            subprocess.run(['gcc', '-O3', '-march=native', '-o', str(exe), str(ROOT / 'scripts' / 'gyroid_levels.c'),
                            '-lm'], check=True)
        with open(out, 'wb') as f:
            subprocess.run([str(exe), str(N), str(M)], stdout=f, check=True)
    a = np.fromfile(out)
    F, f, A = a[:M], a[M:2 * M], a[2 * M:]
    i0 = (M - 1) // 2
    c = np.linspace(-1.5, 1.5, M)[i0:]
    return c, F[i0:] - F[i0::-1], f[i0:] + f[i0::-1], A[i0:] + A[i0::-1]


def invert(c, vf, dv, rho):
    j = np.searchsorted(vf, rho) - 1
    x0, x1, y0, y1 = vf[j], vf[j + 1], c[j], c[j + 1]
    m0, m1, hh = 1 / dv[j], 1 / dv[j + 1], vf[j + 1] - vf[j]
    t = (rho - x0) / hh
    return ((2 * t ** 3 - 3 * t ** 2 + 1) * y0 + (t ** 3 - 2 * t ** 2 + t) * hh * m0 + (-2 * t ** 3 + 3 * t ** 2) * y1
            + (t ** 3 - t ** 2) * hh * m1)


def levels(N, d):
    c, vf, dv, At = run(N, d)
    cs = np.array([invert(c, vf, dv, r) for r in RHO])
    return cs, np.interp(cs, c, At)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--reuse', help='folder with lin_<N>.bin from an earlier run')
    a = ap.parse_args()
    d = Path(a.reuse) if a.reuse else Path(tempfile.mkdtemp())
    L2, L4, L8 = levels(200, d), levels(400, d), levels(800, d)
    rich = lambda f, c: (4 * f - c) / 3
    c, A = rich(L8[0], L4[0]), rich(L8[1], L4[1])
    c_err = float(np.abs(c - rich(L4[0], L2[0])).max())
    A_err = float(np.abs(A / rich(L4[1], L2[1]) - 1).max())
    out = dict(description='Sheet gyroid {|g| <= c}: level c*(rho) and area of both sheet faces per L^2 '
                           '(scripts/gyroid_levels.py)', method='per-voxel linearized g, N = 400/800, Richardson',
               c_abs_error=c_err, area_rel_error=A_err, rho=RHO.tolist(),
               c=[float('%.9f' % x) for x in c], area=[float('%.7f' % x) for x in A])
    p = ROOT / 'lattice' / 'data' / 'gyroid_levels.json'
    p.write_text(json.dumps(out, indent=0))
    print(f'{p}: {len(RHO)} levels, c error {c_err:.1e}, area error {A_err:.1e}')
    sys.exit(0)

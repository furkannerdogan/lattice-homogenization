"""Sheet gyroid: exact target geometry, surface projection, curved C3D10, geometric error of a mesh.

Target body (unit cell of size L): { x : |g(x)| <= c*(rho) },
    g = cos(kx) sin(ky) + cos(ky) sin(kz) + cos(kz) sin(kx),  k = 2 pi / L   (Schneider & Kumar 2023, Eq. 1).
c*(rho) is fixed per density (lattice/data/gyroid_levels.json, scripts/gyroid_levels.py): every mesh
level approximates the same body, so a refinement study measures discretization error only. The table
also holds the exact surface area A(c*) of the two sheet faces, used as the reference for the meshed area.
The level surfaces |g| = c are smooth for c < sqrt(2) (critical values of g: +-sqrt(2), +-1.5), i.e.
for every density in the table.

Curved elements: midside nodes of the quadratic tetrahedra on the sheet surface are moved onto |g| = c*
(Newton steps along grad g). Straight-edged C3D10 approximate a curved surface with O(h^2) error in
position; with the midside nodes on the surface the error is O(h^3).
"""
import json
from pathlib import Path

import numpy as np

_TABLE = None
TET_EDGES = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
# boundary face (local corners) -> its three edges (indices into TET_EDGES), in the order ab, bc, ca
TET_FACES = [((0, 1, 2), (0, 1, 2)), ((0, 1, 3), (0, 4, 3)), ((0, 2, 3), (2, 5, 3)), ((1, 2, 3), (1, 5, 4))]


def table():
    global _TABLE
    if _TABLE is None:
        _TABLE = json.loads((Path(__file__).resolve().parent / 'data' / 'gyroid_levels.json').read_text())
    return _TABLE


def level(rho):
    """c*(rho): vol{|g| <= c} / L^3 = rho, from the table (linear interpolation on a 0.001 grid; the
    interpolation error is below 1e-7 in c)."""
    t = table()
    r = np.asarray(t['rho'])
    if not r[0] <= rho <= r[-1]:
        raise ValueError(f'gyroid level table covers rho = {r[0]} ... {r[-1]}')
    return float(np.interp(rho, r, t['c']))


def exact_area(rho, L):
    """Area of both sheet faces in one cell, mm^2."""
    t = table()
    return float(np.interp(rho, t['rho'], t['area'])) * L * L


def g(x, L):
    k = 2.0 * np.pi / L
    return (np.cos(k * x[..., 0]) * np.sin(k * x[..., 1]) + np.cos(k * x[..., 1]) * np.sin(k * x[..., 2])
            + np.cos(k * x[..., 2]) * np.sin(k * x[..., 0]))


def grad_g(x, L):
    k = 2.0 * np.pi / L
    cx, cy, cz = np.cos(k * x[..., 0]), np.cos(k * x[..., 1]), np.cos(k * x[..., 2])
    sx, sy, sz = np.sin(k * x[..., 0]), np.sin(k * x[..., 1]), np.sin(k * x[..., 2])
    return k * np.stack([-sx * sy + cz * cx, cx * cy - sy * sz, cy * cz - sz * sx], -1)


def project(x, sign, c, L, max_step, box=None, iters=8):
    """Points x moved onto g = sign * c by Newton steps along grad g. With box, a point on a cell-face
    plane moves only within that plane (its periodic image, on the opposite plane, then moves the same
    way). Returns (x_new, converged)."""
    x = np.array(x, float)
    x0 = x.copy()
    fixed = np.zeros(x.shape, bool)
    if box is not None:
        pl = on_plane(x, box, 1e-6 * L)
        fixed = pl[:, :3] | pl[:, 3:]
    for _ in range(iters):
        gv, dg = g(x, L), np.where(fixed, 0.0, grad_g(x, L))
        n2 = np.einsum('ij,ij->i', dg, dg)
        x = x - (np.divide(gv - sign * c, n2, out=np.zeros_like(n2), where=n2 > 0))[:, None] * dg
    ok = (np.abs(g(x, L) - sign * c) < 1e-10) & (np.linalg.norm(x - x0, axis=1) <= max_step)
    return np.where(ok[:, None], x, x0), ok


def periodic_key(x, box, L):
    """Integer key equal for a node and its periodic images (coordinates reduced to [0, L))."""
    B = np.asarray(box, float)
    xc = np.where(np.abs(x - B) < 1e-6 * L, 0.0, x)
    return np.round(xc / (1e-5 * L)).astype(np.int64) @ np.array([1, 1 << 21, 1 << 42], np.int64)


def with_images(ids, key_of_ids, all_ids, all_keys):
    """ids plus every node in all_ids sharing a periodic key with one of them."""
    return np.union1d(ids, all_ids[np.isin(all_keys, key_of_ids)])


# ---------------------------------------------------------------------------------------------
# quadratic tetrahedra (Abaqus C3D10 order: corners 0-3, edges 01, 12, 20, 03, 13, 23)
# ---------------------------------------------------------------------------------------------
def _gauss01(n):
    p, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (p + 1), 0.5 * w


def tet_rule(n=4):
    """Collapsed (Duffy) Gauss rule on the reference tet {xi, eta, zeta >= 0, sum <= 1}; n = 4 integrates
    polynomials of degree 7 exactly (the Jacobian of a curved C3D10 is cubic)."""
    u, wu = _gauss01(n)
    U, V, W = np.meshgrid(u, u, u, indexing='ij')
    WU, WV, WW = np.meshgrid(wu, wu, wu, indexing='ij')
    xi, eta, zeta = U, V * (1 - U), W * (1 - U) * (1 - V)
    wt = WU * WV * WW * (1 - U) ** 2 * (1 - V)
    return np.stack([xi.ravel(), eta.ravel(), zeta.ravel()], 1), wt.ravel()


def tet10_dshape(p):
    """dN/d(xi, eta, zeta) of the 10 shape functions at points p (npts, 3) -> (npts, 10, 3)."""
    lam = np.stack([1 - p.sum(1), p[:, 0], p[:, 1], p[:, 2]], 1)
    dl = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    out = np.zeros((len(p), 10, 3))
    for i in range(4):
        out[:, i] = (4 * lam[:, i] - 1)[:, None] * dl[i]
    for e, (i, j) in enumerate(TET_EDGES):
        out[:, 4 + e] = 4 * (lam[:, j][:, None] * dl[i] + lam[:, i][:, None] * dl[j])
    return out


def tet10_detj(nodes, t10, p):
    """det J at reference points p for every element -> (nelem, npts)."""
    dN = tet10_dshape(p)
    out = np.empty((len(t10), len(p)))
    for s in range(0, len(t10), 20000):
        x = nodes[t10[s:s + 20000]]                                      # (e, 10, 3)
        J = np.einsum('eai,pak->epik', x, dN)                            # dx_i / dxi_k
        out[s:s + 20000] = np.linalg.det(J)
    return out


def tet10_volumes(nodes, t10):
    p, w = tet_rule(4)
    return tet10_detj(nodes, t10, p) @ w


def _check_points():
    p, _ = tet_rule(3)
    corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    mids = np.array([(corners[i] + corners[j]) / 2 for i, j in TET_EDGES])
    return np.vstack([p, corners, mids, [[0.25, 0.25, 0.25]]])


# ---------------------------------------------------------------------------------------------
# surface of a gyroid mesh
# ---------------------------------------------------------------------------------------------
def on_plane(x, box, tol):
    """(n, 6) bool: point on plane x=0, x=L, y=0, y=L, z=0, z=L."""
    L = np.asarray(box, float)
    return np.concatenate([np.abs(x) < tol, np.abs(x - L) < tol], 1)


def surface_faces(t10, nodes, box, tol):
    """Boundary faces of the tet mesh that lie on the sheet surface (not on the cell faces).
    Returns (corners (f, 3), midsides (f, 3)) as node ids; midsides in the order ab, bc, ca."""
    cor = np.vstack([t10[:, list(f)] for f, _ in TET_FACES])
    mid = np.vstack([t10[:, [4 + e for e in es]] for _, es in TET_FACES])
    key = np.sort(cor, 1)
    _, idx, cnt = np.unique(key, axis=0, return_index=True, return_counts=True)
    b = idx[cnt == 1]
    cor, mid = cor[b], mid[b]
    pl = on_plane(nodes, box, tol)
    in_cell_face = (pl[cor[:, 0]] & pl[cor[:, 1]] & pl[cor[:, 2]]).any(1)
    return cor[~in_cell_face], mid[~in_cell_face]


def curve_midsides(nodes, t10, box, c, L, h, min_ratio=0.2):
    """Moves the midside nodes of surface edges onto |g| = c. A midside node on a cell-face plane moves
    within it, like its periodic image, so opposite faces keep matching nodes. An element whose det J
    drops below min_ratio times its straight value at a check point has its moved midside nodes taken
    back half way, repeatedly (straight once the remaining fraction is below 0.1).
    Returns (nodes, stats)."""
    nodes = nodes.copy()
    tol = 1e-6 * L
    cor, mid = surface_faces(t10, nodes, box, tol)
    a = cor[:, [0, 1, 2]].ravel()
    b = cor[:, [1, 2, 0]].ravel()
    m_ids = mid.ravel()
    # project only edges whose both ends lie on the same sheet face (a vertex that could not be moved
    # onto the surface keeps its edges straight)
    ga, gb = g(nodes[a], L), g(nodes[b], L)
    on_surf = (np.abs(np.abs(ga) - c) < 1e-8) & (np.abs(np.abs(gb) - c) < 1e-8) & (np.sign(ga) == np.sign(gb))
    m_ids, first = np.unique(m_ids[on_surf], return_index=True)
    m_sign = np.sign(ga[on_surf])[first]
    straight = nodes.copy()
    new, ok = project(nodes[m_ids], m_sign, c, L, max_step=0.5 * h, box=box)
    # a midside node off the face planes must not end on or beyond one; a node on a face plane must
    # move with all its periodic images
    on_pl = on_plane(nodes[m_ids], box, tol).any(1)
    inside = ok & (on_pl | (~on_plane(new, box, 1e3 * tol).any(1) & np.all((new > 0) & (new < np.asarray(box)), 1)))
    keys = periodic_key(nodes[m_ids], box, L)
    bad_keys = keys[on_pl & ~inside]
    inside &= ~(on_pl & np.isin(keys, bad_keys))
    moved, target, mkeys = m_ids[inside], new[inside], keys[inside]
    nodes[moved] = target
    # element validity (see docstring); periodic images always share the same fraction
    pts = _check_points()
    det0 = tet10_detj(straight, t10, np.array([[0.25, 0.25, 0.25]]))[:, 0]
    alpha = np.ones(len(moved))
    pos = np.full(len(nodes), -1)
    pos[moved] = np.arange(len(moved))
    idx = np.where(np.isin(t10, moved).any(1))[0]
    for _ in range(12):
        ratio = tet10_detj(nodes, t10[idx], pts).min(1) / det0[idx]
        bad = idx[ratio < min_ratio]
        if not len(bad):
            break
        hit = np.zeros(len(moved), bool)
        hit[pos[np.intersect1d(t10[bad, 4:].ravel(), moved)]] = True
        hit |= np.isin(mkeys, mkeys[hit] if hit.any() else []) & on_plane(straight[moved], box, tol).any(1)
        alpha[hit] = np.where(alpha[hit] > 0.1, alpha[hit] * 0.5, 0.0)
        alpha[alpha < 0.1] = 0.0
        nodes[moved] = straight[moved] + alpha[:, None] * (target - straight[moved])
        idx = np.where(np.isin(t10, moved[hit]).any(1))[0]
    idx = np.where(np.isin(t10, moved).any(1))[0]
    rmin = float((tet10_detj(nodes, t10[idx], pts).min(1) / det0[idx]).min()) if len(idx) else 1.0
    reverted_full, partial = int((alpha == 0).sum()), int(((alpha > 0) & (alpha < 1)).sum())
    n_surf_edges = len(np.unique(mid.ravel()))
    return nodes, dict(surface_midsides=int(n_surf_edges), midsides_on_surface=int((alpha == 1).sum()),
                       midsides_partly=partial, midsides_reverted=reverted_full, min_detj_ratio=rmin)


def _tri_rule(n=4):
    u, wu = _gauss01(n)
    U, V = np.meshgrid(u, u, indexing='ij')
    WU, WV = np.meshgrid(wu, wu, indexing='ij')
    return np.stack([U.ravel(), (V * (1 - U)).ravel()], 1), (WU * WV * (1 - U)).ravel()


def surface_samples(nodes, cor, mid, n=4):
    """Points, outward-free area weights of curved 6-node triangles (corners + midsides)."""
    p, w = _tri_rule(n)
    r, s = p[:, 0], p[:, 1]
    la, lb, lc = 1 - r - s, r, s
    N = np.stack([la * (2 * la - 1), lb * (2 * lb - 1), lc * (2 * lc - 1), 4 * la * lb, 4 * lb * lc, 4 * lc * la], 1)
    dNr = np.stack([-(4 * la - 1), 4 * lb - 1, 0 * r, 4 * (la - lb), 4 * lc, -4 * lc], 1)
    dNs = np.stack([-(4 * la - 1), 0 * r, 4 * lc - 1, -4 * lb, 4 * lb, 4 * (la - lc)], 1)
    x = nodes[np.hstack([cor, mid])]                                     # (f, 6, 3)
    X = np.einsum('pa,fai->fpi', N, x)
    xr = np.einsum('pa,fai->fpi', dNr, x)
    xs = np.einsum('pa,fai->fpi', dNs, x)
    dA = np.linalg.norm(np.cross(xr, xs), axis=2) * w
    return X, dA


def geometry_error(nodes, t10, box, rho, c, L, h):
    """Meshed geometry against the exact body: volume fraction, area of the two sheet faces, distance
    of the meshed surface from |g| = c (first-order distance (|g| - c) / |grad g| at surface quadrature
    points, in units of h)."""
    vol = tet10_volumes(nodes, t10).sum()
    vf = vol / float(np.prod(box))
    cor, mid = surface_faces(t10, nodes, box, 1e-6 * L)
    X, dA = surface_samples(nodes, cor, mid)
    sgn = np.sign(g(nodes[cor], L).mean(1))[:, None]
    d = (sgn * g(X, L) - c) / np.linalg.norm(grad_g(X, L), axis=2)
    A, A_ex = float(dA.sum()), exact_area(rho, L)
    return dict(vf_mesh=float(vf), vf_error=float(vf - rho), area_mesh=A, area_exact=A_ex,
                area_error_rel=float(A / A_ex - 1), dist_max_h=float(np.abs(d).max() / h),
                dist_rms_h=float(np.sqrt((d ** 2 * dA).sum() / dA.sum()) / h))

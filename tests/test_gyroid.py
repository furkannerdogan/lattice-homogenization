"""Gyroid geometry: fixed level table, curved quadratic tetrahedra, geometric error of the meshes."""
import numpy as np

from lattice import gyroid, mesh
from lattice.geometry import L_DEFAULT
from lattice.pbc import BoxCell, periodic_classes


def test_level_table_reproduces_density():
    # independent sanity check by midpoint sampling (sampling noise up to ~5e-4 at N = 160)
    N = 160
    c = (np.arange(N) + 0.5) / N
    X, Y, Z = np.meshgrid(c, c, c, indexing='ij')
    ag = np.abs(gyroid.g(np.stack([X, Y, Z], -1), 1.0))
    for rho in (0.1, 0.3, 0.5, 0.7):
        assert abs((ag <= gyroid.level(rho)).mean() - rho) < 6e-4


def test_area_table_mid_surface():
    # both sheet faces collapse onto the mid surface as rho -> 0: area -> 2 x 3.0919 L^2
    t = gyroid.table()
    assert abs(t['area'][0] / 2 - 3.0919) < 2e-3
    assert t['c_abs_error'] < 1e-5 and t['area_rel_error'] < 1e-3


def test_curved_tet_quadrature_exact():
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, 0, 0], [.5, .5, 0], [0, .5, 0], [0, 0, .5],
                      [.5, 0, .5], [0, .5, .5]], float)
    t = np.arange(10)[None]
    assert np.isclose(gyroid.tet10_volumes(nodes, t)[0], 1 / 6)
    nodes[5] += [0.08, 0.06, 0.03]                                       # curve one edge
    p4, w4 = gyroid.tet_rule(4)
    p6, w6 = gyroid.tet_rule(6)
    v4 = gyroid.tet10_detj(nodes, t, p4) @ w4
    v6 = gyroid.tet10_detj(nodes, t, p6) @ w6
    assert np.isclose(v4[0], v6[0], rtol=1e-12)


def test_gyroid_mesh_fixed_geometry_and_surface():
    L = L_DEFAULT
    ms = [mesh.build_mesh('gyroid', 0.3, n_t=nt) for nt in (2, 2.5)]
    for m in ms:
        i = m.info
        assert i['level_c'] == gyroid.level(0.3)                         # same body at every level
        periodic_classes(m.nodes, BoxCell(*m.box))
        assert abs(i['geometry']['vf_error']) < 1e-3 and abs(i['geometry']['area_error_rel']) < 2e-3
        assert i['min_detj_ratio'] >= 0.2
        # curved midside nodes lie on the sheet surface
        cor, mid = gyroid.surface_faces(m.elements, m.nodes, m.box, 1e-6 * L)
        on = np.abs(np.abs(gyroid.g(m.nodes[np.unique(mid)], L)) - i['level_c']) < 1e-9
        assert on.mean() > 0.9

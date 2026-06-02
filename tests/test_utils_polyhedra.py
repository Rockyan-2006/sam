import numpy as np

from samesh.utils.polyhedra import (
    golden_ratio,
    tetrahedron,
    octohedron,
    cube,
    icosahedron,
    dodecahedron,
    standard,
    swirl,
)


class TestGoldenRatio:
    def test_value(self):
        phi = golden_ratio()
        assert abs(phi - 1.6180339887) < 1e-6

    def test_property(self):
        phi = golden_ratio()
        assert abs(phi * phi - phi - 1) < 1e-10


class TestTetrahedron:
    def test_shape(self):
        t = tetrahedron()
        assert t.shape == (4, 3)

    def test_vertices_symmetric(self):
        t = tetrahedron()
        # all vertices have abs components == 1
        assert np.all(np.abs(t) == 1)

    def test_equidistant(self):
        t = tetrahedron()
        dists = []
        for i in range(4):
            for j in range(i + 1, 4):
                dists.append(np.linalg.norm(t[i] - t[j]))
        assert np.allclose(dists, dists[0], atol=1e-10)


class TestOctohedron:
    def test_shape(self):
        o = octohedron()
        assert o.shape == (6, 3)

    def test_unit_distance_from_origin(self):
        o = octohedron()
        norms = np.linalg.norm(o, axis=1)
        assert np.allclose(norms, 1.0)


class TestCube:
    def test_shape(self):
        c = cube()
        assert c.shape == (8, 3)

    def test_vertices_all_pm1(self):
        c = cube()
        assert np.all(np.abs(c) == 1)

    def test_equidistant_from_origin(self):
        c = cube()
        norms = np.linalg.norm(c, axis=1)
        assert np.allclose(norms, norms[0])


class TestIcosahedron:
    def test_shape(self):
        i = icosahedron()
        assert i.shape == (12, 3)

    def test_unit_normed(self):
        i = icosahedron()
        norms = np.linalg.norm(i, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-10)


class TestDodecahedron:
    def test_shape(self):
        d = dodecahedron()
        assert d.shape == (20, 3)

    def test_equidistant_from_origin(self):
        d = dodecahedron()
        norms = np.linalg.norm(d, axis=1)
        assert np.allclose(norms, norms[0], atol=1e-10)


class TestStandard:
    def test_default_shape(self):
        s = standard()
        # n=8, two elevation rings of 8 + 2 poles = 18
        assert s.shape == (18, 3)

    def test_custom_n(self):
        s = standard(n=4)
        assert s.shape == (10, 3)  # 2 * 4 + 2

    def test_includes_poles(self):
        s = standard()
        # last two should be poles on z axis
        assert np.allclose(s[-2], [0, 0, 1])
        assert np.allclose(s[-1], [0, 0, -1])


class TestSwirl:
    def test_default_shape(self):
        s = swirl()
        assert s.shape == (120, 3)

    def test_custom_n(self):
        s = swirl(n=10)
        assert s.shape == (10, 3)

    def test_all_finite(self):
        s = swirl(n=50, cycles=2)
        assert np.all(np.isfinite(s))

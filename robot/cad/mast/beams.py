"""A small frame calculator: straight beams between points in space, loads, sag, stress resultants and how it sways.

Linear, static and modal, 12 degrees of freedom a beam (bending, stretch and twist; no shear). Units: N, m, kg.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh


@dataclass(frozen=True)
class Section:
    """area m2, Iy and Iz m4 (bending in the beam's own z and y direction), J m4, E and G Pa, kg per m"""

    A: float
    Iy: float
    Iz: float
    J: float
    E: float = 69e9
    G: float = 26e9
    kg_m: float = 0.0


class Frame:
    def __init__(self):
        self.p, self.beams, self.mass, self.fixed, self.springs = [], [], {}, {}, []

    def node(self, x, y, z):
        self.p.append((x, y, z))
        return len(self.p) - 1

    def beam(self, a, b, s: Section, up=(0, 0, 1), pins=False):
        """`up`: roughly the beam's own z direction. pins: both ends turn freely (a strut)."""
        self.beams.append((a, b, s, np.array(up, float), pins))
        return len(self.beams) - 1

    def line(self, pts, s, up=(0, 0, 1)):
        return [self.beam(a, b, s, up) for a, b in zip(pts, pts[1:])]

    def spring(self, a, b, k):
        """k: 6 stiffnesses (N/m, N m/rad) between two nodes at the same place, or to the ground if b is None"""
        self.springs.append((a, b, np.asarray(k, float)))

    def rigid(self, a, b):
        """A very stiff link."""
        self.beam(a, b, Section(1e-2, 1e-5, 1e-5, 1e-5, 210e9, 80e9, 0), up=(0.3, 0.4, 0.866))

    def _local(self, a, b, s, up, pins):
        pa, pb = np.array(self.p[a]), np.array(self.p[b])
        L = np.linalg.norm(pb - pa)
        ex = (pb - pa) / L
        if abs(ex @ up) > 0.99:
            up = np.array([1.0, 0, 0])
        ey = np.cross(up, ex)
        ey /= np.linalg.norm(ey)
        R = np.vstack([ex, ey, np.cross(ex, ey)])
        k = np.zeros((12, 12))
        ea = s.E * s.A / L
        k[np.ix_([0, 6], [0, 6])] = ea * np.array([[1, -1], [-1, 1]])
        if not pins:
            k[np.ix_([3, 9], [3, 9])] = s.G * s.J / L * np.array([[1, -1], [-1, 1]])
            for (v, t, sg), i in (((1, 5, 1), s.Iz), ((2, 4, -1), s.Iy)):
                e = s.E * i / L**3
                ids = [v, t, v + 6, t + 6]
                g = np.array([1, sg, 1, sg])
                k[np.ix_(ids, ids)] = e * np.array([[12, 6 * L, -12, 6 * L], [6 * L, 4 * L * L, -6 * L, 2 * L * L],
                                                    [-12, -6 * L, 12, -6 * L], [6 * L, 2 * L * L, -6 * L, 4 * L * L]]) * np.outer(g, g)
        T = np.kron(np.eye(4), R)
        return k, T, L

    def _assemble(self):
        n = 6 * len(self.p)
        K, M = np.zeros((n, n)), np.full(n, 1e-6)
        for a, b, s, up, pins in self.beams:
            k, T, L = self._local(a, b, s, up, pins)
            ids = np.r_[6 * a:6 * a + 6, 6 * b:6 * b + 6]
            K[np.ix_(ids, ids)] += T.T @ k @ T
            m = s.kg_m * L / 2
            for q in (a, b):
                M[6 * q:6 * q + 3] += m
                M[6 * q + 3:6 * q + 6] += m * L * L / 12 + 1e-7
        for a, b, k in self.springs:
            i = np.arange(6 * a, 6 * a + 6)
            K[i, i] += k
            if b is not None:
                j = np.arange(6 * b, 6 * b + 6)
                K[j, j] += k
                K[i, j] -= k
                K[j, i] -= k
        for q, (kg, inertia) in self.mass.items():
            M[6 * q:6 * q + 3] += kg
            M[6 * q + 3:6 * q + 6] += inertia
        free = np.setdiff1d(np.arange(n), [6 * q + d for q, ds in self.fixed.items() for d in ds])
        return K, M, free

    def solve(self, loads, gravity=(0, 0, 0)):
        """loads {node: 6 numbers}; gravity: acceleration on every mass. Returns (moves n x 6, [end forces per beam, local])."""
        K, M, free = self._assemble()
        f = np.zeros(len(M))
        for q, v in loads.items():
            f[6 * q:6 * q + 6] += v
        for d in range(3):
            f[d::6] += M[d::6] * gravity[d]
        u = np.zeros(len(M))
        u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
        ends = []
        for a, b, s, up, pins in self.beams:
            k, T, _ = self._local(a, b, s, up, pins)
            ends.append(k @ T @ u[np.r_[6 * a:6 * a + 6, 6 * b:6 * b + 6]])
        return u.reshape(-1, 6), ends

    def modes(self, n=4):
        """The lowest sway frequencies (Hz) and their shapes."""
        K, M, free = self._assemble()
        r, N = np.sqrt(M[free]), len(free)
        # by way of how far things give (the inverse): that keeps the slow modes exact beside the very stiff links
        give = r[:, None] * np.linalg.solve(K[np.ix_(free, free)], np.diag(r))
        w, v = eigh((give + give.T) / 2, subset_by_index=[N - n, N - 1])
        full = np.zeros((len(M), n))
        full[free] = v[:, ::-1] / r[:, None]
        return 1 / np.sqrt(w[::-1]) / 2 / np.pi, full.T.reshape(n, -1, 6)


def square_tube(a, t, E=69e9, rho=2700):
    b = a - 2 * t
    A, i = a * a - b * b, (a**4 - b**4) / 12
    return Section(A, i, i, t * (a - t) ** 3, E, E / 2.66, A * rho)

"""Kinematic operators shared between synthetic source and decoder. No problem instances."""
from itertools import combinations_with_replacement
from functools import lru_cache
import numpy as np
from scipy.special import roots_legendre


@lru_cache(None)
def symmetric(n):
    """Columns embed the normalized symmetric power in an ordered tensor product."""
    e = np.eye(n)
    pair = list(combinations_with_replacement(range(n), 2))
    S = np.array([np.kron(e[i], e[j]) if i == j else
                  (np.kron(e[i], e[j])+np.kron(e[j], e[i])) / np.sqrt(2)
                  for i, j in pair]).T
    return S, pair


def geometry(h, w):
    n = len(w)
    I = np.eye(n)
    S, _ = symmetric(n)
    A = S.T @ (np.kron(h, I) + np.kron(I, h)) @ S
    contact = np.array([S.T @ np.kron(w, v) for v in I]).T
    B = np.linalg.qr(contact)[0]
    return A, B


def surface(x, J):
    x = np.asarray(x, dtype=complex)
    return 2 / (x + np.sqrt(x-2*J) * np.sqrt(x+2*J))


def single(h, w, x, J):
    return np.linalg.inv(np.asarray(x)[..., None, None]*np.eye(len(w))
                         - h - surface(x, J)[..., None, None] * np.outer(w, w))


@lru_cache(None)
def legendre(n):
    return roots_legendre(n)


def G0(h, w, E, J, nq):
    """Two-particle noninteracting retarded core Green function.
    Valid for these one-particle models with no bound states inside/outside the band.
    """
    R = 2*J
    cuts = [-R] + [x for x in (E-R, E+R) if -R < x < R] + [R]
    levels=np.linalg.eigvalsh(h)
    cuts=sorted(set(cuts+[x for x in np.r_[levels,E-levels] if -R<x<R]))
    n = len(w)
    S, _ = symmetric(n)
    t, q = legendre(nq)
    out = np.zeros((S.shape[1], S.shape[1]), complex)
    for a, b in zip(cuts[:-1], cuts[1:]):
        x = (a+b)/2 + (b-a)/2 * np.sin(t*np.pi/2)
        weight = q * (np.pi/2) * (b-a)/2 * np.cos(t*np.pi/2)
        rho = -single(h, w, x, J).imag / np.pi
        gr = single(h, w, E-x, J)
        out += S.T @ np.einsum('kij,klm,k->iljm', rho, gr, weight).reshape(n*n,n*n) @ S
    return out


def relative(a, b):
    return float(np.linalg.norm(a-b) / max(1e-20, np.linalg.norm(b)))

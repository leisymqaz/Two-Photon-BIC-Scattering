"""Synthetic apparatus only. No decoder imports this module."""
from pathlib import Path
import numpy as np
from common import symmetric, G0

DIR = Path(__file__).resolve().parent
J=1.5
h0=np.array([[669,300,0],[300,-131,0],[0,0,469]])/700
w0=np.array([1,1,2])/4
shifts=[-1,-.8,-1.2,-.98,-1.001,-.999]
TRUTH={f'p{i}':(h0,w0,[g,-1,-1]) for i,g in enumerate(shifts)}

def endpoint(h, w, x):
    """Direct scattering BVP. Unit incoming plane wave at lead site j=0.
    Return reflection and energy-normalized core wavefunction.
    Does not call the rational m inversion or the decoder's leg convention.
    """
    k = np.arccos(x/(2*J))
    M = np.block([[x*np.eye(len(w))-h, -w[:,None]],
                  [w[None,:], np.array([[-J*np.exp(1j*k)]])]])
    z = np.linalg.solve(M, np.r_[w, J*np.exp(-1j*k)])
    return z[-1], z[:-1]/np.sqrt(2*np.pi*2*J*np.sin(k))


def product(h, w, E, xs):
    S, _ = symmetric(len(w))
    return np.stack([np.sqrt(2) * S.T @ np.kron(endpoint(h,w,x)[1], endpoint(h,w,E-x)[1])
                     for x in xs], axis=1)


def synthesize(h, w, g, path):
    # Both grids and number of channels are fixed, independent of the sample.
    x_fit = 2*J*np.cos((np.arange(24)+.37)*np.pi/24)
    x_test = 2*J*np.cos((np.arange(9)+.68)*np.pi/9)
    x = np.r_[x_fit, x_test]
    r = np.array([endpoint(h,w,xi)[0] for xi in x])
    train = np.array([-3.31,-2.21,-1.92,-1.47,-.92,-.61,-.28,.13,.31,.72,1.14,1.56,2.12,2.61,3.56,4.32])
    test = np.array([-3.52,-1.82,-.48,.21,.91,1.67,3.78])
    energies = np.r_[train, test]
    S, pairs = symmetric(len(w))
    V = np.diag([g[i] if i == j else 0. for i,j in pairs])
    splits, raw = [], []
    for E in energies:
        lo, hi = max(-2*J,E-2*J), min(2*J,E+2*J)
        # Distinct unordered input and output pairs. No permutation-diagonal points.
        u = lo + (hi-lo)*np.linspace(.09,.43,7)
        v = lo + (hi-lo)*np.linspace(.11,.45,7)
        assert max(u.max(),v.max()) < E/2 and np.min(abs(u[:,None]-v[None,:])) > 1e-3
        incoming = product(h,w,E,u)
        outgoing = product(h,w,E,v).conj()  # minus state by time reversal
        F0 = G0(h,w,E,J,480)
        T = np.linalg.solve(np.eye(len(V))-V@F0, V)
        # Connected S2 kernel, coefficient of delta(Eout-Ein); actual endpoint phases.
        raw.append(-2j*np.pi * outgoing.conj().T @ T @ incoming)
        splits.append([u,v])
    np.savez_compressed(path, J=J, x=x, r=r, x_fit_count=len(x_fit),
                        E=energies, E_fit_count=len(train), split=np.array(splits), S2c=np.array(raw))

if __name__ == '__main__':
    d = DIR/'port_data'
    d.mkdir(exist_ok=True)
    for tag, model in TRUTH.items():
        synthesize(*model, d/f'{tag}.npz')
        print('generated', tag, flush=True)

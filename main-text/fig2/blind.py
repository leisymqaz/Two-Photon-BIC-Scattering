"""Blind static inversion: read one complex reflection and connected kernel at a time.
No import of the apparatus, hidden model, dark energies, or physical Kerr axes.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.linalg import svd
from common import symmetric, geometry, G0, single, surface, relative

DIR = Path(__file__).resolve().parent
ALLOWED = {'J','x','r','x_fit_count','E','E_fit_count','split','S2c'}


def single_calibration(x, r, J):
    k = np.arccos(x/(2*J))
    z = x/(2*J)
    assert np.min(abs(1+r))>1e-10, 'Skip one-body poles.'
    y = (np.exp(-1j*k)+r*np.exp(1j*k))/(2*(1+r))  # m(x)/(2J)
    assert np.max(abs(y.imag)) < 1e-8
    y = y.real
    errors = []
    for n in range(1,len(x)//2+1):
        # y = p(z)/q(z), degree(p)<n, monic q(z), degree(q)=n.
        b = np.polynomial.polynomial.polyvander(z,n-1)
        A = np.column_stack((b*y[:,None], -b))
        f = -y*z**n
        weight = 1/np.hypot(1.,y)
        c, _, rank, _ = np.linalg.lstsq(weight[:,None]*A, weight*f, rcond=None)
        err = float(np.linalg.norm(weight*(A@c - f))/np.linalg.norm(weight*f))
        errors.append(err)
        if err < 1e-11 and rank == 2*n:
            break
    else:
        raise ValueError('no identifiable minimal rational fit within the sampled degrees')
    p = np.polynomial.Polynomial(c[n:])
    q = np.polynomial.Polynomial(np.r_[c[:n],1.])
    roots = q.roots()
    assert np.max(abs(roots.imag)) < 1e-8
    roots = np.sort(roots.real)
    residues = (2*J)**2 * p(roots)/q.deriv()(roots)
    assert np.min(residues)>0.
    h = np.diag(2*J*roots)
    w = np.sqrt(residues)
    edge = min(np.linalg.eigvalsh(2*J*np.eye(n) + s*h - np.outer(w,w)/J).min() for s in (-1,1))
    assert edge > 0, 'reference G0 would need an extra discrete term'
    info = {'degree':n, 'scaled_residual_by_degree':errors,
            'canonical_poles':np.diag(h).tolist(), 'positive_residues':residues.tolist(),
            'one_particle_edge_margin':float(edge)}
    return h,w,info


def reflect(h,w,x,J):
    m = np.sum(w[None,:]**2 / (x[:,None]-np.diag(h)[None,:]), axis=1)
    k = np.arccos(x/(2*J))
    return (m - J*np.exp(-1j*k))/(J*np.exp(1j*k)-m)


def shell(h,w,E,J,pair,A,B):
    """Known lead phases factor out; wave uses real bare surface density."""
    S,_ = symmetric(len(w))

    def wave(x):
        return np.sqrt(-surface(x,J).imag/np.pi) * (single(h,w,x,J)@w)

    def columns(x):
        return np.stack([S.T@np.kron(wave(t),wave(E-t)) for t in x],axis=1)

    def phase(x):
        k = np.arccos(x/(2*J))
        p = np.arccos((E-x)/(2*J))
        return np.exp(-1j*(k+p))

    u,v = pair
    assert max(u.max(),v.max()) < E/2 and np.min(abs(u[:,None]-v[None,:])) > 1e-9
    factor = -4j*np.pi * np.outer(phase(v),phase(u))
    G = G0(h,w,E,J,320)
    Sigma = B.T @ (E*np.eye(len(A))-A-np.linalg.inv(G)) @ B
    U,V = columns(u),columns(v).conj()
    c = B.T @ np.linalg.solve(G,U)
    d = B.T @ np.linalg.solve(G.conj().T,V)
    assert min(np.linalg.matrix_rank(c),np.linalg.matrix_rank(d))==len(w)
    shell_error = max(relative(G@B@c,U), relative(G.conj().T@B@d,V))
    H = B.T @ G @ B

    def inverse(connected):
        t = connected / factor
        dressed = H + np.linalg.pinv(d.conj().T) @ t @ np.linalg.pinv(c)
        bare = np.linalg.solve(np.eye(len(w))+dressed@Sigma, dressed)
        return ((bare+bare.conj().T)/2).real

    def forward(bare):
        dressed = np.linalg.solve(np.eye(len(w))-bare@Sigma, bare)
        return factor*(d.conj().T @ (dressed-H) @ c)

    return inverse,forward,shell_error


def realize(z,F,rtol=1e-9):
    """Block Loewner realization. Residue ranks, not number of distinct poles, count."""
    left = list(zip(z[::2],F[::2]))
    right = list(zip(z[1::2],F[1::2]))
    L = np.block([[(a-b)/(x-y) for y,b in right] for x,a in left])
    D = np.block([[(x*a-y*b)/(x-y) for y,b in right] for x,a in left])
    u,s,vh = svd(L)
    n = int(np.count_nonzero(s > s[0]*rtol))
    u,v = u[:,:n],vh[:n,:].T
    C = np.concatenate(F[1::2],axis=1) @ v
    B = u.T @ np.concatenate(F[::2],axis=0)
    P = -u.T @ L @ v
    H = -u.T @ D @ v

    def predict(z):
        return C @ np.linalg.solve(z*P-H,B)

    roots,vec = np.linalg.eig(np.linalg.solve(P,H))
    assert np.max(abs(roots.imag))<1.e-5
    groups = []
    for root in np.sort(roots.real):
        if groups and abs(groups[-1][-1]-root) < 1e-5:
            groups[-1].append(root)
        else:
            groups.append([root])
    distinct = np.array([np.mean(group) for group in groups])
    # Sum the spectral projectors before estimating a repeated residue.
    right=np.linalg.solve(vec,np.linalg.solve(P,B))
    res=[]
    for x in distinct:
        mask=abs(roots.real-x)<1e-5
        mat=((C@vec[:,mask])@right[mask]).real
        res.append((mat+mat.T)/2)
    poles = []
    for x,m,group in zip(distinct,res,groups):
        r = int(np.linalg.matrix_rank(m,tol=1e-6))
        assert r==len(group) and np.linalg.eigvalsh((m+m.T)/2).min()>-1e-6
        poles.append([float(x),r])
    info = {'singular':(s/s[0]).tolist(), 'visible_order':n, 'visible_poles_and_ranks':poles,
            'loewner_last_kept':float(s[n-1]/s[0]), 'loewner_first_rejected':float(s[n]/s[0])}
    return predict,info


def dark_count(A,B,predict,visible,J):
    free = np.linalg.eigvalsh(A)
    poles = visible['visible_poles_and_ranks']

    def inertia_spectrum(x):
        ref = B.T @ np.linalg.solve(x*np.eye(len(A))-A,B)
        g = predict(x)-ref
        return np.linalg.eigvalsh((g+g.T)/2)

    def far_count(x):
        a = inertia_spectrum(x)
        return int(np.count_nonzero(abs(a)>1e-10)),int(np.count_nonzero(a > 1e-10))

    rank,base = far_count(-7*J)
    assert (rank,base) == far_count(-8*J)

    def positive(x):
        if rank==0:
            return 0
        a = inertia_spectrum(x)
        return int(np.sum(a[np.argsort(abs(a))][-rank:]>0))

    def count(x):
        visible_below = sum(r for p,r in poles if p<x)
        return positive(x)-base+int(np.count_nonzero(free<x))-visible_below

    grid = np.linspace(-3.97*J,3.97*J,2506)
    y = np.array([count(x) for x in grid])
    steps = []
    assert np.all(np.diff(y)>=0) and y[0]==0 and y[-1]==len(A)-visible['visible_order']
    for i in np.where(np.diff(y)!=0)[0]:
        lo,hi = grid[i],grid[i+1]
        m = int(y[i+1]-y[i])
        left = int(y[i])
        for _ in range(26):
            p = (lo+hi)/2
            if count(p)==left:
                lo=p
            else:
                hi=p
        step = float((lo+hi)/2)
        steps.append({'energy':step, 'multiplicity':m,
                      'distance_to_free_pole':float(np.min(abs(free-step))),
                      'distance_to_visible_pole':float(min(abs(p-step) for p,_ in poles)),
                      'positive_inertia_bracket_1e-4':[positive(step-1e-4),positive(step+1e-4)]})
    return {'core_dimension':len(A),'reference_poles_with_multiplicity':free.tolist(),
            'difference_generic_rank_estimate':rank, 'positive_inertia_far_left':base,
            'dark_steps':steps, 'total_dark':int(y[-1])}


def decode(path):
    with np.load(path,allow_pickle=False) as d:
        assert set(d.files)==ALLOWED
        J = float(d['J'])
        x,r,ex = d['x'],d['r'],int(d['x_fit_count'])
        E,spl,obs,ne = d['E'],d['split'],d['S2c'],int(d['E_fit_count'])
    assert obs.ndim==3 and len(obs)==len(E) and len(np.unique(E))==len(E)
    h,w,lin = single_calibration(x[:ex],r[:ex],J)
    lin['fit_samples'] = ex
    lin['holdout_samples'] = len(x)-ex
    lin['max_abs_r_holdout_error'] = float(np.max(abs(reflect(h,w,x[ex:],J)-r[ex:])))
    A,B = geometry(h,w)
    shells = [shell(h,w,e,J,sp,A,B) for e,sp in zip(E,spl)]
    fit = np.array([shells[i][0](obs[i]) for i in range(ne)])
    predict,vis = realize(E[:ne],fit)
    dark = dark_count(A,B,predict,vis,J)
    # Neither held-out kernel nor inferred held-out F was used above.
    s2_error,f_error = [],[]
    for i in range(ne,len(E)):
        inverse,forward,_ = shells[i]
        pred = predict(E[i])
        s2_error.append(relative(forward(pred),obs[i]))
        f_error.append(relative(pred,inverse(obs[i])))
    return {'one_particle':lin, 'configurations':1,
            'S2_fit_energies':ne,'S2_holdout_energies':len(E)-ne,
            'raw_kernel_shape_per_energy':list(obs.shape[1:]),
            'min_abs_sampled_total_energy':float(np.min(abs(E))),
            'max_shell_residual':float(max(x[2] for x in shells)),
            'max_heldout_relative_S2c':max(s2_error),
            'max_heldout_relative_F':max(f_error), **vis,**dark}

if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('files',nargs='*',type=Path)
    cli.add_argument('-o','--out',type=Path,default=DIR/'blind_results.json')
    args = cli.parse_args()
    data = {}
    for path in args.files or sorted((DIR/'port_data').glob('*.npz')):
        item = data[path.stem] = decode(path)
        print(path.name, 'one-body', item['one_particle']['degree'],
              'visible', item['visible_order'], 'dark', item['dark_steps'],
              'r/S2c/F errors', item['one_particle']['max_abs_r_holdout_error'],
              item['max_heldout_relative_S2c'],item['max_heldout_relative_F'], flush=True)
    args.out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')

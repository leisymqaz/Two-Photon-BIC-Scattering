"""Independent replay of D08.5 Fig. 1, Eq. (5), and SI §S2.

Units: Delta=1. The convolution uses the exact open one-photon resolvent,
not a finite-chain truncation or nonzero artificial linewidth.
"""
from argparse import ArgumentParser
from functools import lru_cache
from itertools import combinations_with_replacement
import csv, json
from pathlib import Path
import numpy as np
from scipy.special import roots_legendre

J = 2.
HS = np.array([-11., -3., 5., 13.])/4
W = np.full(4, .5)
G_KERR = np.array([6., 2., -2., -6.])
X_IN = np.array([-3.30, -2.55, -1.80, -1.05])
X_OUT = np.array([-3.10, -2.35, -1.60, -.90])
ONE_NODES = np.array([-3.65, -2.90, -2.05, -.87, .16, 1.31, 2.52, 3.58])
PROJECTIONS = np.arange(-4, 5)
WW = np.outer(W, W)


def surface(energy):
    """Retarded lead surface Green function on and off the real band."""
    x = np.asarray(energy, float)
    g = np.empty(x.shape, complex)
    mask = abs(x) <= 2*J
    g[mask] = (x[mask] - 1j*np.sqrt(np.maximum(0, (2*J)**2 - x[mask]**2)))/(2*J*J)
    q = x[~mask]
    g[~mask] = 2/(q + np.sign(q)*np.sqrt(q*q - (2*J)**2))
    return g


def green1(energy):
    return np.linalg.inv((np.asarray(energy)[..., None, None]-HS)*np.eye(4)
                         - surface(energy)[..., None, None]*WW)


def one_in(x):
    x = np.asarray(x)
    assert np.all(np.abs(x) < 2*J)
    k = np.arccos(x/(2*J))
    factor = 1j*np.exp(-1j*k)*np.sqrt(np.sin(k)/(np.pi*J))
    return factor[..., None]*(green1(x) @ W)


def one_reflection(x):
    x = np.asarray(x)
    k = np.arccos(x/(2*J))
    m = np.sum(W**2/(x[..., None]-HS), axis=-1)
    return (J*np.exp(-1j*k)-m)/(m-J*np.exp(1j*k))


def calibrate_one():
    x = ONE_NODES
    k = np.arccos(x/(2*J))
    s = one_reflection(x)
    recovered_m = (J*(np.exp(-1j*k)+np.exp(1j*k)*s)/(1+s)).real
    # m(x)=num_3(x)/(x**4 + den_3(x)); eight unknowns.
    v = np.vstack([x**i for i in range(4)]).T
    a = np.linalg.solve(np.concatenate((v, -recovered_m[:,None]*v), axis=1),
                        recovered_m*x**4)
    denominator = np.r_[a[4:], 1.]
    pole = np.sort(np.polynomial.polynomial.polyroots(denominator).real)
    residue = np.polynomial.polynomial.polyval(pole, a[:4])/np.polynomial.polynomial.polyval(
        pole, np.polynomial.polynomial.polyder(denominator))
    assert np.max(abs(pole-HS)) < 2e-12
    assert np.max(abs(residue-W**2)) < 2e-12
    return {'incident_energies':x.tolist(), 'poles': pole.tolist(), 'residues':residue.tolist()}


@lru_cache(maxsize=None)
def legendre(order):
    return roots_legendre(order)


@lru_cache(maxsize=None)
def pair_green_double(E, order):
    # From S10 in the double-occupation basis: integrate the first exact
    # spectral density and use the one-body Green function for photon two.
    # Both photon permutations are accounted for by integrating the full band.
    bp = sorted({-2*J, 2*J, *HS, *[q for q in np.r_[E-HS,E-2*J,E+2*J]
                                     if -2*J < q < 2*J]})
    u, weights = legendre(order)
    v = np.sin(.5*np.pi*u)
    dv = .5*np.pi*np.cos(.5*np.pi*u)
    out = np.zeros((4,4), complex)
    for a,b in zip(bp[:-1],bp[1:]):
        x = (a+b)/2 + (b-a)/2*v
        col = green1(x)@W
        rho = (np.sqrt(np.maximum(0, (2*J)**2-x*x))/(2*np.pi*J**2))[:, None, None]*(
            col[:,:,None]*col[:,None,:].conj())
        out += np.einsum('i,ijk,ijk->jk', weights*(b-a)/2*dv, rho, green1(E-x))
    return out


def row_columns(E, split, active):
    return (np.sqrt(2)*one_in(split)*one_in(E-split))[:,active].T


def scattering(E, g, order):
    active = np.flatnonzero(g)
    m = np.diag(1/g[active]) - pair_green_double(E, order)[np.ix_(active,active)]
    phi_in = row_columns(E, X_IN, active)
    phi_out = row_columns(E, X_OUT, active)
    # Outgoing normalized columns differ by unimodular one-photon phases,
    # irrelevant to the singular values. For signed count register via S19.
    block = -2j*np.pi*phi_out.conj().T @ np.linalg.solve(m,phi_in)
    sv = np.linalg.svd(block, compute_uv=False)
    z = phi_in.conj().T @ np.linalg.solve(m,phi_in)
    p = .5*(z+z.conj().T)
    q = (z-z.conj().T)/(2j)
    # When active rank is 2, count on its exact range, not a floating
    # sign of the two theoretical zero eigenvalues in channel space.
    if len(active) < len(X_IN):
        b = np.linalg.qr(phi_in.conj().T,mode='reduced')[0]
        p,q = b.conj().T @ p @ b, b.conj().T @ q @ b
    inertia = np.array([int(np.count_nonzero(np.linalg.eigvalsh(p-t*q)>0))
                        for t in PROJECTIONS])
    return float(np.prod(sv[:len(active)])), inertia


def core_dark(e,g):
    hs = np.diag(HS)
    ij = list(combinations_with_replacement(range(4),2))
    states = []
    for i,j in ij:
        x = np.zeros((4,4))
        if i==j: x[i,j] = 1
        else: x[i,j]=x[j,i]=1/np.sqrt(2)
        states.append(x)
    ens = [HS[i]+HS[j]+(g[i] if i==j else 0) for i,j in ij]
    idx = np.flatnonzero(np.abs(np.array(ens)-e)<1e-12)
    b = np.stack([states[i]@W for i in idx],axis=1)
    rank = int(np.linalg.matrix_rank(b,tol=1e-12))
    assert np.linalg.matrix_rank(np.column_stack([np.linalg.matrix_power(hs,m)@W 
                                                   for m in range(4)])) == 4
    assert np.max(abs(HS)) + np.dot(W,W)/J < 2*J
    return len(idx),rank,len(idx)-rank


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('out/fig1'))
    parser.add_argument('--order',type=int,default=320)
    parser.add_argument('--points',type=int,default=9)
    parser.add_argument('--plot',action='store_true')
    args=parser.parse_args()
    assert args.order>=128 and args.points>=3
    args.out.mkdir(parents=True,exist_ok=True)
    e_list = [0.5,-1.5]
    offsets=np.geomspace(1e-4,1e-2,args.points)
    cases=[]
    rows=[]
    for e,want in zip(e_list,[2,0]):
        mult, rank, dark=core_dark(e,G_KERR)
        cminus=scattering(e-1e-4,G_KERR,args.order)[1]
        cplus=scattering(e+1e-4,G_KERR,args.order)[1]
        jump=cplus-cminus
        assert dark==want and np.array_equal(jump,np.full(9,want)), (e,jump)
        slopes=[]
        for sign in [-1,1]:
            p=[scattering(e+sign*d,G_KERR,args.order)[0] for d in offsets]
            slope=float(np.polyfit(np.log(offsets),np.log(p),1)[0])
            assert abs(slope-2)<.10,(e,sign,slope)
            slopes.append(slope)
            rows.extend({'energy_e':e,'delta':float(d*sign),'Pi_4':v} for d,v in zip(offsets,p))
        check=[]
        for sign in [-1,1]:
            p=scattering(e+sign*1e-4,G_KERR,args.order)[0]
            p480=scattering(e+sign*1e-4,G_KERR,480)[0]
            check.append(abs(p/p480-1))
        cases.append({'energy':e,'core_multiplicity':mult,'contact_rank':rank,
                      'dark_multiplicity':dark,'net_signed_jumps':jump.tolist(),
                      'log_slopes_minus_plus':slopes,'relative_quadrature_difference':check})
    g2=np.array([4.,0.,-4.,0.])
    j2=scattering(-1.5+1e-4,g2,args.order)[1]-scattering(-1.5-1e-4,g2,args.order)[1]
    assert core_dark(-1.5,g2)[2]==1 and np.all(j2==1),j2
    states=[]
    for i,j in [(0,3),(1,2)]:
        vec=np.zeros(4)
        vec[i],vec[j]=1.,-1.
        x=np.outer(vec,vec)/2
        h_pair=HS[:,None]*x+x*HS[None,:]+np.diag(G_KERR*np.diag(x))
        states.append((float(np.linalg.norm(x@W)),float(np.linalg.norm(h_pair-.5*x))))
    assert max(max(v) for v in states)<1e-13
    info={'panel_a_dark_state_residuals':states,
          'first_boundary_moment_site_weights':(G_KERR*W**2).tolist(),
          'figure':'D08.5 Fig. 1 independent calculation','quadrature_order':args.order,
          'one_photon_calibration':calibrate_one(),'projections':PROJECTIONS.tolist(),'cases':cases,
          'S2_rank_two_interaction':{'g':g2.tolist(),'net_signed_jumps':j2.tolist()}}
    with (args.out/'sweep.csv').open('w',newline='',encoding='utf-8') as fp:
        writer=csv.DictWriter(fp,fieldnames=['energy_e','delta','Pi_4'])
        writer.writeheader()
        writer.writerows(rows)
    (args.out/'verification.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(1,2,figsize=(8,3.3))
        for case,color in zip(cases,('#468da7','#d87166')):
            e=case['energy']
            for sign,style in [(-1,'--'),(1,'-')]:
                select=[a for a in rows if a['energy_e']==e and np.sign(a['delta'])==sign]
                ax[0].loglog([abs(x['delta']) for x in select],[x['Pi_4'] for x in select],
                             style,color=color,label=f'e={e:g}, sign {sign:+}')
            ax[1].plot(PROJECTIONS,case['net_signed_jumps'],'o',c=color,label=f'e={e:g}')
        ax[0].set(xlabel='|E-e| / Delta',ylabel='product of 4 singular values')
        ax[1].set(xlabel='projection t',ylabel='net positive-inertia jump',yticks=[0,1,2])
        for a in ax:a.legend(fontsize='small')
        fig.tight_layout()
        fig.savefig(args.out/'fig1_bc_replay.pdf')
        plt.close(fig)
    print(json.dumps(info,indent=2))


if __name__=='__main__':
    main()

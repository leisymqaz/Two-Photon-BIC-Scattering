"""Q059 S7 fresh records (no archived numerical inputs).
Physical-site lead endpoint + independent retarded convolution -> connected amplitude.
The published decoder receives the resulting NPZ only, no simulator Hamiltonian.
"""
import json
import numpy as np
from pathlib import Path
from scipy.linalg import svdvals
import blind
J=2.
E_FIT=[-2.2,-1.83,-1.21,-.94,-.48,-.13,.16,.62,1.11,1.56,2.08,2.55]
E_TEST=[-1.55,.35,1.7]
IN=[-1.24,.41,.93]
OUT=[-1.20,.59,.86]
def wave(h,w,x,sign):
    phase=np.exp(1j*sign*np.arccos(x/(2*J)))
    m=np.empty((4,4),complex); m[:3,:3]=x*np.eye(3)-h; m[3,:3]=-w;m[:3,3]=-w;m[3,3]=x-J/phase
    v=np.linalg.solve(m,np.r_[w,J*phase-x])
    return v[3],v[:3]/np.sqrt(2*np.pi*(2*J)*np.sqrt(1-(x/(2*J))**2))
def surf(x):
    root=np.where(abs(x)<=2*J,1j,np.sign(x))*np.sqrt(abs((2*J)**2-x*x))
    return (x-root)/(2*J*J)
def Gdd(h,w,E,order):
    # The double-occupancy block of the kernel is a Hadamard integral, from
    # <ii| A tensor B |jj>=A_ij B_ij. Integrate one particle on its continuum.
    knots={-2*J,2*J,E-2*J,E+2*J}
    ev=np.linalg.eigvalsh(h)
    for center in [*ev,*(E-ev)]:
        knots.update(center+d for d in (-.25,-.05,0,.05,.25))
    knots=np.array(sorted(x for x in knots if -2*J<=x<=2*J))
    t,q=np.polynomial.legendre.leggauss(order); theta=(t+1)*np.pi/4
    x=(knots[:-1,None]+np.diff(knots)[:,None]*np.sin(theta)**2).ravel()
    wt=(np.diff(knots)[:,None]*np.sin(2*theta)*q*np.pi/4).ravel()
    def green(x): return np.linalg.inv(x[:,None,None]*np.eye(3)-h-surf(x)[:,None,None]*np.outer(w,w))
    a=green(x); rho=(a.swapaxes(-2,-1).conj()-a)/(2j*np.pi)
    return np.einsum('t,tij,tij->ij',wt,rho,green(E-x)),np.linalg.norm(np.einsum('t,tij->ij',wt,rho)-np.eye(3))
def emit(h,w,path):
    x=np.linspace(-1.743,1.737,25); ix=np.arange(len(x)); x=x[np.r_[ix[ix%5!=4],ix[ix%5==4]]]
    r=np.array([wave(h,w,s,1)[0] for s in x])
    E=np.array(E_FIT+E_TEST); V=np.diag([2.,1.,-2.]); split=[]; obs=[]; dmesh=0.;dmass=0.
    for e in E:
        rg,err=Gdd(h,w,e,64);coarse,_=Gdd(h,w,e,40)
        dmesh=max(dmesh,float(np.linalg.norm(rg-coarse)/np.linalg.norm(rg)));dmass=max(dmass,float(err))
        T=np.linalg.solve(np.eye(3)-V@rg,V)
        splits=np.array([[min(a,e-a) for a in anchors] for anchors in (IN,OUT)])
        legs=[np.column_stack([np.sqrt(2)*wave(h,w,a,sign)[1]*wave(h,w,e-a,sign)[1]
              for a in xs]) for xs,sign in zip(splits,[1,-1])]
        obs.append(-2j*np.pi*legs[1].conj().T@T@legs[0]);split.append(splits)
    np.savez_compressed(path,x=x,r=r,x_fit_count=20,E=E,split=split,S2c=obs,E_fit_count=12,J=J)
    return dict(two_body_convolution_40_vs_64_max_relative=dmesh,one_body_spectral_mass_max_error=dmass)
def decode(path):
    """Inputs to this function are just the port record path; no h,w or known dark energies."""
    with np.load(path,allow_pickle=False) as z:
        assert set(z.files)==blind.ALLOWED
        x=z['x'];r=z['r'];ne=int(z['E_fit_count']);nx=int(z['x_fit_count'])
        E=z['E'];split=z['split'];obs=z['S2c'];lead=float(z['J'])
    h,w,one=blind.single_calibration(x[:nx],r[:nx],lead)
    one_err=float(np.max(abs(blind.reflect(h,w,x[nx:],lead)-r[nx:])))
    A,B=blind.geometry(h,w)
    shells=[blind.shell(h,w,e,lead,sp,A,B) for e,sp in zip(E,split)]
    F=np.array([sh[0](s) for sh,s in zip(shells,obs)])
    dz=np.block([[(fl-fr)/(zl-zr) for zr,fr in zip(E[1:ne:2],F[1:ne:2])] for zl,fl in zip(E[:ne:2],F[:ne:2])])
    sv=svdvals(dz);srel=sv/sv[0]
    predict,vis=blind.realize(E[:ne],F[:ne],1e-7)
    dark=blind.dark_count(A,B,predict,vis,lead)
    pairs_err=max(blind.relative(sh[1](predict(e)),o) for e,sh,o in zip(E[ne:],shells[ne:],obs[ne:]))
    if one_err>1e-8 or pairs_err>1e-8: raise ArithmeticError('Heldout parity check fails.')
    return dict(protocol='fixed device study energy schedule; noise-free synthetic connected plane-wave scattering kernels, not lab data',
            single_fit=nx,single_heldout=len(x)-nx,pair_fit=ne,pair_heldout=len(E)-ne,
            port_matrix_shape=list(obs.shape[1:]), single_holdout_max_absolute=one_err, pair_holdout_max_relative=float(pairs_err),
            sigma6_relative=float(srel[5]), spectrum_relative=srel.tolist(), rank_cutoff=1e-7,
            visible_order=vis['visible_order'],dark_count=dark['total_dark'],dark_steps=dark['dark_steps'])
def port_run(h,w,out,tag):
    path=out/(tag+'_new_port_record.npz')
    forward=emit(h,w,path)
    ans=decode(path);ans['quadrature_checks']=forward
    return ans


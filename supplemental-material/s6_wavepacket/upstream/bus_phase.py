"""Three-site all-attractive bus: independent coherent connected transfer and finite-packet closure.
Units: Delta=1, hbar=1, J=1.5. Real reciprocal h and w; one tight-binding lead.
The observable is vacuum-to-two coherence, not counts or an unconditional probability.
Zero-temperature local dephasing jump sqrt(2*gamma)*n_j gives effective h-i*gamma and
g_j-2i*gamma in that block. Zero-temperature loss jump sqrt(2*gamma)*a_j instead
gives h-i*gamma without the Kerr correction. No thermal excitation or extra ports.
All resonances refine forward quadrature only, never the phase gate. 
"""
import numpy as np, scipy
from scipy.special import roots_legendre
from functools import lru_cache
from pathlib import Path
import json
J=1.5
E0=.34
h=np.array([[669,300,0],[300,-131,0],[0,0,469]],dtype=float)/700
w=np.array([1.,1.,2.])/4
g1s=np.array([-1.,-.8,-1.2,-.98,-1.001,-.999])
lamb,U=np.linalg.eigh(h)
wc=U.T@w
@lru_cache(None)
def leg(n):return roots_legendre(n)
def one(x,g):
    z=np.asarray(x,dtype=complex)
    s=(z-np.sqrt(z-2*J)*np.sqrt(z+2*J))/(2*J**2)
    dz=z[...,None]-lamb+1j*g
    z1,z2,z3=dz.T
    a,b,c=wc
    den=z1*z2*z3-s*(a*a*z2*z3+b*b*z1*z3+c*c*z1*z2)
    d1=z2*z3-s*(b*b*z3+c*c*z2)
    d2=z1*z3-s*(a*a*z3+c*c*z1)
    d3=z1*z2-s*(a*a*z2+b*b*z1)
    e12=s*a*b*z3; e13=s*a*c*z2; e23=s*b*c*z1
    adj=np.array([[d1,e12,e13],[e12,d2,e23],[e13,e23,d3]]).transpose(2,0,1)
    return U@(adj/den[:,None,None])@U.T
def u(x,g):
    ret=one(x,g)@w
    return ret*(1j*np.exp(-1j*np.arccos(x/(2*J)))*np.sqrt(np.sqrt(4*J**2-x*x)/(2*np.pi*J**2)))[...,None]
def prod(E,x,g):
    return np.sqrt(2)*u(x,g)*u(E-x,g)
def g2(E,g,n=32):
    # Internal loss g refers to the single-particle coherence pole, NOT a linewidth.
    p,t=leg(n)
    m=np.array([-.65,-.43,-.36,-.33,-.30,-.23,.40,.67,.95,1.10,1.27,1.60])
    c=np.unique(np.r_[-2*J,2*J,E-2*J,E+2*J,m,E-m])
    a,b=c[:-1,None],c[1:,None]
    x=((a+b)/2+(b-a)/2*np.sin(p*np.pi/2)).ravel()
    jac=((b-a)*np.pi/4*np.cos(p*np.pi/2)*t).ravel()
    if g:
        x=np.r_[x,c[0]-((1-p)/(1+p))**2,c[-1]+((1+p)/(1-p))**2]
        jac=np.r_[jac,4*(1-p)/(1+p)**3*t,4*(1+p)/(1-p)**3*t]
    rho=-np.imag(one(x,g))/np.pi
    out=np.einsum("k,kij,kij->ij",jac,rho,one(E-x,g),optimize=False)
    return (out+out.T)/2
def legs(E,g,sx=0.,n=24):
    scale=2*J
    a,b=max(-scale,E-scale),min(scale,E+scale)
    x=a+(b-a)*np.array([.345,.406,.471,.354,.415,.478])
    if not sx:
        z=prod(E,x,g)
    else:
        p,t=leg(n)
        r=4*p;d=4*t*sx; amp=np.exp(-r*r/4)
        weight=d*amp/np.sqrt(np.sum(d*amp**2))
        assert np.min(np.diff(np.sort(x)))>8*sx and x.max()+4*sx<E/2
        z=np.einsum("k,ikj->ij",weight,prod(E,(x[:,None]+r*sx).ravel(),g).reshape((6,n,3)))
    return z[:3].T,z[3:]
def deph_fraction(kind):
    if kind=='deph':return 1.
    if kind=='loss':return 0.
    fraction=float(kind)
    assert 0<=fraction<=1
    return fraction
def raw(E,g=0,n=32,ks=g1s,sx=0.,nr=24,kind='deph'):
    if abs(E-E0)<1e-10 and not g:
        return (raw(E-1e-5,g,n,ks,sx,nr,kind)+raw(E+1e-5,g,n,ks,sx,nr,kind))/2
    I,O=legs(E,g,sx,nr)
    K=np.array([[k,-1.,-1.] for k in ks])-2j*g*deph_fraction(kind)
    T=np.linalg.inv(np.eye(3)/K[...,None]-g2(E,g,n=n))
    return -2j*np.pi*O@T@I
def closure(m):
    return np.linalg.det(m)/(m[...,1,1]*(m[...,0,0]*m[...,2,2]-m[...,0,2]*m[...,2,0]))
def stat(arr):
    y=closure(arr)
    return np.cos(np.angle(y[1]*y[0].conj()))

def poles(g,kind='deph',ks=g1s,n=24):
    # Real-axis Newton linearization only guides quadrature; no fitted data or decisions depend on it
    K=np.array([[k,-1.,-1.] for k in ks])-2j*g*deph_fraction(kind)
    positions=[]
    for C in K:
        det=lambda E: np.linalg.det(np.diag(1/C)-g2(E,g,n))
        x=E0
        for _ in range(5):
            d=det(x)/((det(x+.00001)-det(x-.00001))/.00002)
            x-=d.real
        positions.append([x-E0,abs(d.imag)])
    return np.array(positions)
def total(g,kind='deph',ks=g1s,nE=12):
    p,t=leg(nE); knots=list(np.linspace(-.036,.036,9))
    for x,wt in poles(g,kind,ks):
        if 1e-10<wt<.003 and abs(x)<.036:
            knots.append(x)
            while wt<.008:
                knots.extend([x-wt,x+wt]);wt*=5
    c=np.unique([round(x,13) for x in knots if abs(x)<=.036]);a,b=c[:-1,None],c[1:,None]
    return ((a+b)/2+(b-a)/2*p).ravel(),((b-a)/2*t).ravel()
def integrate(g,kind='deph',ks=g1s,nE=12,n=26,sx=.004,nr=24):
    e,d=total(g,kind,ks,nE)
    arr=np.stack([raw(E0+x,g,n,ks,sx,nr,kind) for x in e])
    return e,d,arr
def packet(integrals,centers=(-.008,.008),sigma=.003):
    e,d,arr=integrals
    w=d*np.exp(-.5*((np.asarray(centers)[...,None]-e)/sigma)**2)
    w/=np.sum(w,axis=-1,keepdims=True)
    return np.tensordot(w,arr,axes=([-1],[0]))

def cn(rng,shape):
    return (rng.standard_normal(shape)+1j*rng.standard_normal(shape))/np.sqrt(2)
def mc(inputs,g,kind='deph',ks=g1s,sigma=.003,trial=3000,seed=20261214,
       noises=(0.,1e-5,3e-5,1e-4),slew=(0.,)):
    # Tests under a specified nuisance distribution; no fit to the test data.
    rng=np.random.default_rng(seed)
    u=rng.uniform(-.001,.001,trial)
    half=rng.uniform(.0075,.0085,trial)
    v=np.stack([u-half,u+half],axis=1)
    row=np.exp(.06*cn(rng,(trial,2,3,1))+1j*.3*rng.standard_normal((trial,2,3,1)))
    col=np.exp(.06*cn(rng,(trial,2,1,3))+1j*.3*rng.standard_normal((trial,2,1,3)))
    err=.7*cn(rng,(trial,1,3,3))+np.sqrt(.51)*cn(rng,(trial,2,3,3))
    slopes=rng.standard_normal((trial,2,3,1))+rng.standard_normal((trial,2,1,3))
    rows=[]
    e,d,arr=inputs
    from scipy.interpolate import CubicSpline
    base=np.linspace(-.0015,.0015,49)
    ctr=np.stack([-.008+base,.008+base],axis=1)
    r=(e-ctr[...,None])/sigma
    W=d*np.exp(-.5*r*r);W/=W.sum(axis=2,keepdims=True)
    def interpolate(values):
        return np.stack([CubicSpline(ctr[:,j],values[:,j],axis=0)(v[:,j]) for j in range(2)],axis=1)
    physical=interpolate(np.tensordot(W,arr,axes=([-1],[0])))
    for delay in slew:
        val=physical.copy()
        if delay:
            # Residual group delay: this effect precedes wavepacket integration and need not cancel.
            # Taylor expansion through 6th order; only used at 0.01 rad rms per sigma in our runs.
            from math import factorial
            for power in range(1,7):
                moment=interpolate(np.tensordot(W*r**power,arr,axes=([-1],[0])))
                val+=moment*(1j*slopes[:,:,None]*delay)**power/factorial(power)
        for noise in noises:
            obs=val*(row*col)[:,:,None]+noise*err[:,:,None]
            y=closure(obs)
            cos=np.cos(np.angle(y[:,1]*y[:,0].conj()))
            ratio=abs(y[:,1]/y[:,0])
            m=np.sqrt(abs(y[:,0]*y[:,1]))
            # Phase alone and a conservative calibrated pattern gate. No "strict BIC" output.
            cross=(cos<-.5)&(m>.02)&(ratio>.5)&(ratio<2)
            touch=(cos>.2)&(m<.02)
            def pct(a): return np.round(np.quantile(a,[.025,.5,.975],axis=0).T,7).tolist()
            for j,k in enumerate(ks):
                rows.append(dict(kind=kind,gamma=g,g1=k,absolute_rms=noise,phase_slope_rms=delay,
                   trial=trial,phase_quantiles=pct(cos[:,j]),ratio_quantiles=pct(ratio[:,j]),
                   amplitude_quantiles=pct(m[:,j]),phase_only_cross=float(np.mean(cos[:,j]<-.2)),
                   cross_like=float(cross[:,j].mean()),touch_like=float(touch[:,j].mean()),
                   unresolved=float(1-cross[:,j].mean()-touch[:,j].mean())))
    return rows
def save_npz(shift=0.,file='bus_packets.npz',gammas=None):
    global h,lamb,U,wc
    h=np.array([[669,300,0],[300,-131,0],[0,0,469]],dtype=float)/700+shift*np.outer(w,w)
    lamb,U=np.linalg.eigh(h);wc=U.T@w
    here=Path(__file__).resolve().parent
    offsets=np.arange(-240,241)*.00005
    gs=np.array([0.,.0001,.0003,.0005,.001,.002,.003,.005,.01])
    if gammas is not None:gs=np.asarray(gammas)
    data=[];pilot=[]
    for g in gs:
        info=integrate(g,kind='deph',ks=g1s,nE=16,n=32,sx=.004,nr=32)
        data.append(packet(info,offsets))
        pilot.append(packet(info))
        print('gamma',g,'cos',stat(pilot[-1]),flush=True)
    np.savez_compressed(here/file,E=E0+offsets,offsets=offsets,gamma=gs,g1=g1s,
        h=h,w=w,J=J,E0=E0,sigma_E=.003,sigma_split=.004,half=.008,
        M=np.array(data),M_wings=np.array(pilot),axes='gamma,E,g1,output,input',
        description='Normalized two-photon coherent packets; local pure dephasing only; zero-temperature; no additive noise')
if __name__=='__main__':
    import sys
    if '--adjusted' in sys.argv:save_npz(.038,'bus_adjusted.npz',[0.,.0005])
    else:save_npz()


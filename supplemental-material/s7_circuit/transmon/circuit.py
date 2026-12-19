"""Q059 circuit feasibility. Frequencies in MHz (energies divided by h); times us.
The four passive nodes are 3 transmons, 1 linear readout/bus mode.
No data file contains an experimentally measured two-photon kernel.
"""
from pathlib import Path
import json,itertools,math
import numpy as np
from scipy.constants import e,h as hP,k
from scipy.linalg import eigh, eigh_tridiagonal, svd
from scipy.optimize import root,least_squares
DIR=Path(__file__).resolve().parent
D=95.0
f0=5000.
Es=.34*D
J=1.5*D
κ=2*J # energy (power) linewidth in MHz; Lindblad rate 2*pi*κ
X=np.array([[-6.,4,1],[4,2,-3],[1,-3,1]])
w=np.array([1.,1.,2.])/4
h0=np.array([[125,65,-14],[65,-67,-14],[-14,-14,56]])/168+.17*np.eye(3)
Cb=90. # bus charging energy, MHz
Cconv=e*e/(2*hP)*1e9 # C in fF when divided by EC in MHz
π=np.pi
Lam0=2/3+2*D/f0

def levels(ec,ej,d=7,nmax=44):
    n=np.arange(-nmax,nmax+1)
    z,U=eigh_tridiagonal(4*ec*n*n, -.5*ej*np.ones(2*nmax),select='i',select_range=(0,d-1))
    z-=z[0]; M=U.T@(n[:,None]*U)
    sgn=np.r_[1,np.cumprod(np.sign(np.diag(M,1)))]
    M*=np.outer(sgn,sgn)
    assert np.max(abs(M[::2,::2]))<1.e-8 and np.max(abs(M[1::2,1::2]))<1.e-8
    M[::2,::2]=0; M[1::2,1::2]=0
    return z,M

def params(h,mk='real'):
    # Solve the single-island capacitance and Josephson energy at each site.
    ecs=[];ejs=[];ds=[]
    for i in range(3):
        f=f0+h[i,i]
        def res(y):
            en,m=levels(*y,d=3)
            r=m[1,2]/(np.sqrt(2)*m[0,1])
            a=-D if mk=='harmonic' else (1-r*r)*(Es-2*h[i,i])-r*r*D
            return [en[1]-f,en[2]-2*en[1]-a]
        x=root(res,[90., (f+90)**2/(8*90)],tol=1e-11)
        assert np.linalg.norm(res(x.x))<1e-7
        ecs.append(x.x[0]);ejs.append(x.x[1])
        z,m=levels(*x.x,d=3)
        ds.append(m[0,1])
    return np.r_[ecs,Cb],np.array(ejs),np.r_[ds,np.sqrt(f0/(16*Cb))]

def design(lam=.75,mk='real',parasitic=False):
    h=D*(h0+lam*np.outer(w,w))
    assert np.max(abs(h@X+X@h-D*np.diag(np.diag(X))-Es*X))<1e-11 and np.max(abs(X@w))<1e-12
    ec,ej,n=params(h,mk)
    target=np.block([[h,D*w[:,None]],[D*w[None,:],np.zeros((1,1))]])
    U=target-np.diag(target.diagonal())
    Jc=U/np.outer(n,n)
    # Hamiltonian H/h=4 sum E_Ci n_i^2 + sum_{i<j} Jc_ij n_i n_j.
    # M in MHz is (e^2/2h) times the inverse Maxwell capacitance.
    M=np.diag(ec)+Jc/8
    C=Cconv*np.linalg.inv(M)
    clean=C.copy()
    if parasitic:
        raise ValueError("This module covers the independent transmon design only")
    return dict(lam=lam,mk=mk,parasitic=parasitic,h=h,ec=ec,ej=ej,Jc=Jc,C=C,clean=clean,capoff=C.sum(axis=1))

def near_bus(C,R=50.):
    # Leading narrow-band power-admittance match into a 50-ohm line through C_c.
    # Treat C_bb as a local fixed-voltage oscillator estimate, not a full fit.
    cc=C*1e-15; omega=2*π*f0*1e6
    a=cc*2*π*κ*1e6*R
    x=np.sqrt(a/(1-a))
    cf=x/(omega*R)
    return dict(series_fF=cf*1e15,susceptance_equiv_fF=cf/(1+x*x)*1e15,omegaCR=x)

def basis(d,top):
    return sorted([t for t in itertools.product(range(d),repeat=4) if sum(t)<=top],key=lambda v:(sum(v),tuple(-q for q in v)))
def matrix_element(ids,op,i):
    a=np.asarray(ids)
    rem=[p for p in range(4) if p!=i]
    return op[a[:,i,None],a[None,:,i]]*np.all(a[:,None,rem]==a[None,:,rem],axis=2)
def transmon_at_freq(ec,ej,df):
    fe=levels(ec,ej,d=3)[0][1]+df
    return float(root(lambda a:levels(ec,a[0],d=3)[0][1]-fe,[ej],tol=1e-12).x[0])

def build(dev,shift=(0.,0.,0.),top=2,nlocal=7,cut=7,full=True,voltage=True,chi=(0,0,0)):
    """Polar-projected low manifolds. 'shift' changes EJ at fixed physical capacitances.
    full=True includes all counterrotating and all higher-transition pair matrix elements
    within a basis of product levels <=cut. Output retains the positive-frequency (one-step)
    part of the dressed voltage. Driven dynamics are not solved in this routine.
    """
    ec=dev['ec'];ej=dev['ej'].copy()
    for i in range(3):
        if shift[i]!=0:ej[i]=transmon_at_freq(ec[i],ej[i],shift[i])
    info=[levels(ec[i],ej[i],nlocal) for i in range(3)]
    mb=np.diag(np.sqrt(np.arange(1,nlocal)*f0/(16*ec[3])),1)
    zbus=f0*np.sqrt(ec[3]/Cb)*np.arange(nlocal)
    # For fixed geometric inductance the zero-point charge rescales as ec^-1/4.
    mb*=np.sqrt(zbus[1]/f0)
    info.append((zbus,mb+mb.T))
    ns=np.array([a[1][0,1] for a in info])
    H1=np.diag([a[0][1]-f0 for a in info])+dev['Jc']*np.outer(ns,ns)
    r=np.array([a[1][1,2]/(np.sqrt(2)*a[1][0,1]) for a in info])
    alpha=np.array([a[0][2]-2*a[0][1] for a in info])
    ids=basis(nlocal,cut if full else top)
    idx=np.asarray(ids); n=idx.sum(1)
    kk=sum(n<=top)
    E=sum(info[i][0][idx[:,i]] for i in range(4))
    H=np.diag(E)
    for i in range(4):
        for j in range(i+1,4):
            if dev['Jc'][i,j]==0:continue
            rem=[p for p in range(4) if p not in (i,j)]
            s=np.all(idx[:,None,rem]==idx[None,:,rem],axis=2)
            if not full:s&=(n[:,None]==n[None,:])&(abs(idx[:,i,None]-idx[None,:,i])==1)
            H+=dev['Jc'][i,j]*s*info[i][1][idx[:,i,None],idx[None,:,i]]*info[j][1][idx[:,j,None],idx[None,:,j]]
    if full:
        # Polar map from each isolated exact eigencluster to the corresponding bare block.
        z,O=eigh(H,subset_by_index=(0,kk-1),driver='evr')
        assert max(abs(z-z[0]-f0*n[:kk]))<.4*f0
        Project=np.zeros_like(O)
        Heff=np.zeros((kk,kk))
        mins=[]
        for t in range(top+1):
            p=np.flatnonzero(n[:kk]==t)
            u,s,v=svd(O[np.ix_(p,p)],full_matrices=False)
            T=u@v
            Project[:,p]=O[:,p]@T.T
            mins.append(min(s))
            Heff[np.ix_(p,p)]=(T*(z[p]-z[0]-t*f0))@T.T
        assert min(mins)>.99
    else:
        Project=np.eye(kk); Heff=H-np.diag(n*f0);mins=[1.]
    # Optional residual diagonal cross terms; not the primary simulation.
    kkdim=n[:kk]
    for val,(i,j) in zip(chi,[(0,1),(0,2),(1,2)]):
        Heff+=np.diag(val*idx[:kk,i]*idx[:kk,j])
    op=[]; nops=[]
    for i in range(4):
        a=Project.T@matrix_element(ids,info[i][1],i)@Project
        op.append(a*(kkdim[:,None]+1==kkdim[None,:])/ns[i])
        a=Project.T@(idx[:,i,None]*Project)
        nops.append(a*(kkdim[:,None]==kkdim[None,:]))
    # Line couples capacitively to node 4; its voltage includes inverse-C off-diagonal admixture.
    c=np.linalg.inv(dev['C'])[-1,:]; c=c*ns/(c[-1]*ns[-1])
    V=sum(c[i]*op[i] for i in range(4)) if voltage else op[-1]
    return dict(H=Heff,op=op,nop=nops,V=V,n=kkdim,ids=ids[:kk],r=r,alpha=alpha,H1=H1,
                ej=ej,voltage=c,min_polar=min(mins),shift=shift)

def state2(s):
    l=np.flatnonzero(s['n']==2);f=np.flatnonzero(s['n']==1)
    return s['H'][np.ix_(l,l)],s['V'][np.ix_(f,l)]

def diagnostics(s):
    A,v=state2(s)
    y=[]
    for it in np.array(s['ids'])[s['n']==2]:
        p=np.repeat(np.arange(4),it); i,j=p
        y.append(0. if j==3 else X[i,j]/s['r'][i] if i==j else np.sqrt(2)*X[i,j])
    y=np.array(y);y/=np.linalg.norm(y)
    e,U=np.linalg.eig(A-1j*π*κ*v.T@v/(2*π))
    k=np.argmax(abs(U.T@y));ψ=U[:,k]
    val=e[k]
    assert -val.imag>-1e-8
    power=max(-4*π*val.imag,0.)
    f0i=(s['n']==1)
    p1=np.linalg.eigvals(s['H'][np.ix_(f0i,f0i)]-1j*κ/2*(s['V'][0,f0i,None]*s['V'][0,None,f0i].reshape(1,-1)))
    return dict(mode_E=float(val.real),offset=float(val.real-Es),radiative_rate_per_us=float(power),
                radiative_linewidth_MHz=float(power/(2*π)),X_overlap=float(abs(ψ@y)**2),
                decay_times_us=(float(1/power) if power>1e-11 else None),
                one_poles_MHz=[[float(t.real),float(-2*t.imag)] for t in sorted(p1,key=lambda u:u.real)])
def trim(dev,**kw):
    """Minimize amplitude, not inferred linewidth. No pole of S is supplied as data."""
    def val(f):
        s=build(dev,f,**kw)
        A,v=state2(s)
        z,U=np.linalg.eig(A-1j*κ/2*v.T@v)
        cand=np.where(abs(z.real-Es)<10)[0]
        # Pick the slowest branch near the target.
        k=cand[np.argmin(abs(z[cand].imag))]
        r=v@U[:,k]
        return np.r_[r.real,r.imag,(z[k].real-Es)/κ]
    ans=least_squares(val,np.zeros(3),diff_step=.0002,bounds=(-3.,3.),gtol=2e-11,ftol=2e-11,xtol=2e-9,max_nfev=45)
    return ans.x, ans.cost

def native(obj):
    if isinstance(obj,dict):return {k:native(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [native(u) for u in obj]
    if isinstance(obj,np.ndarray):return native(obj.tolist())
    if isinstance(obj,np.integer):return int(obj)
    if isinstance(obj,np.floating):return float(obj)
    return obj
def save(f,o):
    (DIR/f).write_text(json.dumps(native(o),indent=2,ensure_ascii=False,allow_nan=False)+'\n')

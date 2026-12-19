"""Q059 independent common-island audit. Frequencies E/h in MHz, capacitance in fF.
No network, fitting to experimental data or external code required."""
from pathlib import Path
from itertools import combinations_with_replacement
import json
import numpy as np
from scipy import constants as sc
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import least_squares
P=Path(__file__).resolve().parent
DELTA=95.0; F0=5000.0; J=1.5*DELTA; Z=50.; EC4=90.0
K=sc.e**2/(2*sc.h)*1e9 # fF MHz, converts inv(C) into EC/h
CB=K/EC4
X=np.array([[-6,4,1],[4,2,-3],[1,-3,1]],float)
w=np.array([1.,1.,2.])/4
h0=np.array([[669.,300,0],[300,-131,0],[0,0,469]])/700*DELTA
E=.34*DELTA
g=w*DELTA
M=2*DELTA/F0
h=h0+2*np.outer(g,g)/F0
def arr(z):
    if isinstance(z,np.ndarray):return z.tolist()
    if isinstance(z,np.generic):return z.item()
    raise TypeError(type(z))
def transmon(ec,ej,N=38):
    """zero offset charge transmon; diagonalized before applying RWA to coupling"""
    ns=np.arange(-N,N+1,dtype=float)
    y,v=eigh_tridiagonal(4*ec*ns**2,np.full(2*N,-.5*ej),select='i',select_range=(0,4))
    y=y-y[0]
    nn=abs(np.diag(v.T@(ns[:,None]*v),1))
    return y,nn
def target(ec_ej,i):
    y,n=transmon(*ec_ej)
    r=n[1]/np.sqrt(2)/n[0]
    alpha=-DELTA+(1-r*r)*(E-2*h[i,i]+DELTA)
    return np.array([y[1]-F0-h[i,i], y[2]-2*y[1]-alpha])
def solve_caps():
    t=[]
    for i in range(3):
        x=least_squares(target,[90.,36500.],x_scale='jac',args=(i,),xtol=1e-14,gtol=1e-12,ftol=1e-14)
        assert max(abs(x.fun))<1e-6
        t.append(x.x)
    ec,ej=np.array(t).T
    local=[transmon(e,j) for e,j in t]
    n=np.array([r[1][0] for r in local]+[np.sqrt(F0/(16*EC4))])
    ef=np.zeros((4,4))
    ef[:3,:3]=h;ef[:3,3]=ef[3,:3]=g
    ef=ef/(8*np.outer(n,n));np.fill_diagonal(ef,np.r_[ec,EC4])
    C=K*np.linalg.inv(ef)
    assert max(abs(C[:2,2]))<1e-12
    C[:2,2]=C[2,:2]=0.
    r=np.array([x[1][1]/np.sqrt(2)/x[1][0] for x in local])
    return C,ej,r,n
def localinfo(C,ej,N=38):
    ef=K*np.linalg.inv(C)
    ec=np.diag(ef)
    local=[transmon(ec[i],ej[i],N) for i in range(3)]
    n=np.array([r[1][0] for r in local]+[np.sqrt(F0/(16*ec[3]))*(ec[3]/EC4)**.25])
    s=8*np.outer(n,n)*ef
    y=np.array([r[0] for r in local])
    np.fill_diagonal(s,np.r_[y[:,1],F0*np.sqrt(ec[3]/EC4)]-F0)
    return dict(h=s,ec=ec,ej=ej,n01=n,alpha=y[:,2]-2*y[:,1],r=np.array([r[1][1]/r[1][0]/np.sqrt(2) for r in local]),C=C,C_ground=C.sum(1),L_bus_nH=1e24/((2*np.pi*F0*1e6)**2*CB))
def basis(n,N):
    if N==0:return np.zeros((1,n),int)
    return np.array([np.bincount(s,minlength=n) for s in combinations_with_replacement(range(n),N)])
def state(r,Nmodes=3):
    b=basis(Nmodes,2)
    y=np.zeros_like(X)
    y[:]=X
    np.fill_diagonal(y,np.diag(X)/r)
    mat=np.zeros((Nmodes,Nmodes));mat[:3,:3]=y
    d=np.array([mat[i,j]*(1. if i==j else np.sqrt(2.)) for i,j in combinations_with_replacement(range(Nmodes),2)])
    return d/np.linalg.norm(d)
def Hsector(H,alpha,r):
    """Explicit N=2 RWA sector. r is the length-3 n12/(sqrt(2)n01)."""
    m=len(H);b=basis(m,2);a=basis(m,1)
    L=np.zeros((m,len(a),len(b)));rr=np.r_[np.asarray(r),np.ones(m-3)]
    for k,row in enumerate(b):
        i,j=np.repeat(np.arange(m),row)
        if i==j:L[i,i,k]=np.sqrt(2)*rr[i]
        else:L[i,j,k]=L[j,i,k]=1.
    H2=np.diag((b@np.diag(H))+((b[:,:3]==2)@np.asarray(alpha))).astype(complex)
    for i,j in np.argwhere(H-np.diag(np.diag(H))):
        H2+=H[i,j]*(L[i].T@L[j])
    return H2,L
def eigencheck(H2,d):
    vals,vec=np.linalg.eig(H2)
    m=abs(d@vec)**2;i=np.argmax(m)
    v=vals[i]
    return dict(energy_MHz=v.real,linewidth_kHz=-2000*v.imag,mode_weight=m[i],residual_kHz=1e3*np.linalg.norm((H2@d)-d*(d@H2@d)),eigen_residual_Hz=1e6*np.linalg.norm(H2@vec[:,i]-v*vec[:,i]))
def check_single(data):
    H=data['h'].astype(complex); H[-1,-1]-=1j*J
    H2,L=Hsector(H,data['alpha'],data['r'])
    d=state(data['r'],4)
    out=eigencheck(H2,d)
    tgt=H2@d-E*d
    out.update(dark_state=d,eq_residual_in_Hz=1e6*np.linalg.norm(tgt),one_linewidths_MHz=np.sort(-2*np.linalg.eigvals(H).imag),jump_norm=np.linalg.norm(np.einsum('i,ijk,k->j',g,L[:3],d)))
    return out

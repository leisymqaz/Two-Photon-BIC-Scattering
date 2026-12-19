"""Rank-1 falsification in the one-excitation sector; extra channels added only once.
All linewidths are rates divided by 2 pi, in MHz unless marked otherwise."""
from redteam import *
from scipy.optimize import brentq
C,ej,r,n=solve_caps()
dat=localinfo(C,ej)
H4=dat['h'].astype(complex); H4[-1,-1]-=1j*J
H2,L=Hsector(H4,dat['alpha'],r)
d=state(r,4)
Y=X.copy();np.fill_diagonal(Y,np.diag(X)/r)
w0=w/np.linalg.norm(w)
Pp=np.eye(3)-np.outer(w0,w0)
s0=np.sqrt(2*(g@g)/J)
v,U=np.linalg.eigh(X)
sel=np.argsort(abs(v))[1:]
val=v[sel];V=U[:,sel]
coeff=2*val**2/np.linalg.norm(Y)**2
def testport(M,secondary=None):
    """M includes the intended primary for calibration. secondary, if supplied,
    is independent of the primary finite-band bus and is thus the sole additional jump."""
    sv=np.linalg.svd(M,compute_uv=False)
    jump=np.einsum('ai,ijk->ajk',M,L[:3])
    ray=np.linalg.norm(jump@d)**2
    assert abs(ray-2*np.linalg.norm(M@X)**2/np.linalg.norm(Y)**2)<1e-10
    res=dict(singular_amplitudes=sv,sv2_over_sv1=sv[1]/sv[0],eta=np.linalg.norm(M@Pp)/sv[0],prepared_rate_kHz=1e3*ray)
    if secondary is not None:
        jump2=np.einsum('ai,ijk->ajk',secondary,L[:3])
        A=sum(j.conj().T@j for j in jump2)
        res['N2_pole']=eigencheck(H2-.5j*A,d)
    return res
def linephase(spacing_um):
    # Two directions of an ideal uniform reciprocal feed. The effective index is a scale,
    # not a prediction of group velocity in the dispersive metamaterial.
    lam_um=sc.c/(2.54*F0)
    x=np.arange(-1,2)*spacing_um
    M=(s0/np.sqrt(2))*w0*np.exp(2j*np.pi*np.array([-1.,1.])[:,None]*x/lam_um)
    return testport(M)
def checkextra(a,i):
    v2=s0*a*V[:,i]
    return testport(np.array([s0*w0,v2]),v2[None,:])
def thresholds():
    budgets=np.array([.01,1.,10.,50.,100.]) # kHz
    rows=[]
    for b in budgets:
        lo,hi=np.sqrt(b/(1e3*s0**2*coeff[::-1]))
        rows.append(dict(budget_kHz=b,eta_sufficient=lo,sv2_over_sv1_guaranteed_excess_if_above=hi,sufficient_dB=20*np.log10(lo),max_common_axis_angle_deg=np.degrees(np.arcsin(lo)),unshielded_tap_spacing_um_for_this_rate=brentq(lambda x:linephase(x)['prepared_rate_kHz']-b,0.,3000.)))
    return rows
def calnoise():
    """After deconvolving the internal response: calibrate M, not the raw S-matrix.
    Entry-wise circular-Gaussian complex error. Frobenius bound, 99% family coverage.
    The synthetic calculation only sets a precision target; it is not a hardware SNR claim."""
    from scipy.stats import gamma
    out=[]
    N,M,Pts=2,3,201
    # Error in each complex M element in units s0. Its squared modulus is exponential.
    for rho in [.0003,.001,.002,.003]:
        eps=rho*np.sqrt(gamma.ppf(1-.01/Pts,a=N*M))
        eta=thresholds()[2]['eta_sufficient']
        limit=eta*(1-eps)-eps
        out.append(dict(Nout=N,Nsites=M,Nfreq=Pts,error_RMS_relative_s1=rho,eps99_over_s1=eps,max_observed_perp_over_s1_permitted=limit))
    return out
def strict_obstruction():
    local,_=Hsector(dat['h'][:3,:3],dat['alpha'],r)
    E2=np.linalg.eigvalsh(local)
    vals=(dat['alpha']-(1-r*r)*(E2[:,None]-2*np.diag(h)))/r**2
    assert np.max(vals)<-91 and np.max(abs(vals[1]+DELTA))<1e-6
    return dict(E2_MHz=E2,D_of_E_MHz=vals,max_D_MHz=vals.max(),min_D_MHz=vals.min())
def main():
    out=dict(note='A two-output calibration, not a proof that all unobserved channels are absent.',nonzero_eigenvalues_X=val,Y_Frobenius_squared=np.linalg.norm(Y)**2,quadratic_coefficients=coeff,reference_s1_squared_MHz=s0*s0,thresholds=thresholds(),parallel=testport(np.array([s0*w0,s0*.12*w0]),(s0*.12*w0)[None,:]),transverse={str(a):[checkextra(a,i) for i in [0,1]] for a in [.001,.005,.01,.012,.02,.05,2.2/26.4,3.5/26.4]},split_taps={str(a):linephase(a) for a in [0.,10.,25.,50.,100.,200.,350.,1000.]},calibration=calnoise())
    out['two_independent_port_obstruction']=strict_obstruction()
    assert abs(out['parallel']['prepared_rate_kHz'])<1e-14
    for a in out['transverse'].values():
        for item in a:
            assert abs(item['sv2_over_sv1']-item['eta'])<1e-12
    (P/'leakage.json').write_text(json.dumps(out,indent=2,default=arr)+'\n')
    print('coefficients',coeff,'s1^2',s0**2,'thresholds',out['thresholds'])
    for a,q in out['transverse'].items():print('amp',a,'rate kHz',[(f['prepared_rate_kHz'],f['N2_pole']['linewidth_kHz']) for f in q])
    for x,vx in out['split_taps'].items():print('spacing',x,'eta',vx['eta'],'kHz',vx['prepared_rate_kHz'])
    print('calibration',out['calibration'])
if __name__=='__main__':main()

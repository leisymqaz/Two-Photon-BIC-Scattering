#!/usr/bin/env python3
"""Fresh Q059 S7: labeled 4-conductor Maxwell C -> circuit -> two-photon observables.
Uses SI design assumptions, but no archived capacitances, field images or port/retention data.
Run with OPENBLAS_NUM_THREADS=1. No commercial software. Decimal rank certificates use integers.
"""
from pathlib import Path
from fractions import Fraction
from decimal import Decimal
from itertools import combinations_with_replacement
import argparse, json, math, hashlib
import numpy as np
from scipy import constants
from scipy.sparse import csr_matrix, diags, kron, eye
from scipy.special import jv

ELECTRODES = ["left", "right", "center", "bus"]
G = np.array([2., 1., -2.])
BASIS = list(combinations_with_replacement(range(3), 2))
J = 2.
R2 = 1/math.sqrt(3)

def canonical(document):
    raw=document['C']
    order=document['order']
    aliases={'centre':'center','middle':'center','central':'center',
             'p0':'left','p1':'center','p2':'right','p3':'bus'}
    order=[aliases.get(x.lower(),x.lower()) for x in order]
    if sorted(order)!=sorted(ELECTRODES) or len(raw)!=4 or any(len(x)!=4 for x in raw):
        raise ValueError("Need named left/center/right/bus 4x4 Maxwell matrix.")
    ix=[order.index(x) for x in ELECTRODES]
    unit={'ff':1, 'f':10**15,'pf':1000,'af':Fraction(1,1000)}[document['units'].lower()]
    return [[Fraction(str(raw[i][j]))*unit for j in ix] for i in ix]

def circuit(matrix):
    c=np.array(matrix,dtype=float)
    if not np.all(np.isfinite(c)) or np.max(abs(c-c.T))>max(1e-10*np.max(abs(c)),1e-15):
        raise ValueError("Expected reciprocal Maxwell C; raw asymmetry too large.")
    # Only remove decimal-level reciprocity roundoff. Preserve raw array separately.
    s=[[ (matrix[i][j]+matrix[j][i])/2 for j in range(4)] for i in range(4)]
    cs=np.array(s,dtype=float)
    if min(np.linalg.eigvalsh(cs))<=0 or max(cs[np.triu_indices(4,1)])>0 or min(cs.sum(axis=1))<0:
        raise ValueError("Not a passive, grounded Maxwell C matrix (off-diagonal entries must be nonpositive).")
    ix=(1,0,2,3)
    mirror=np.max(abs(cs-cs[np.ix_(ix,ix)]))/np.max(abs(cs))
    cm=[[(s[i][j]+s[ix[i]][ix[j]])/2 for j in range(4)] for i in range(4)]
    bus=-sum(cm[i][3] for i in range(3))/3
    if bus<=0: raise ValueError("No coupling to the lead.")
    ratio=[[(-cm[i][j]/bus if i!=j else Fraction(0)) for j in range(4)] for i in range(4)]
    k=np.array(ratio,dtype=float)*R2
    c0=constants.e**2/(2*constants.h*90e6)*1e15
    scale=c0*R2/(2500*float(bus))
    shunt=c0-scale*np.diag(np.array(cm,dtype=float))
    if np.any(shunt<0): raise ValueError("Designed shunts would be negative; change of circuit model needed.")
    h=np.diag([-1.,0,1])+k[:3,:3]
    w=k[:3,3]
    if min(w)<=0: raise ValueError("Three active site-bus couplings required by this comparison.")
    return h,w,ratio,dict(order=ELECTRODES, C_fF_before_spatial_symmetrization=c.tolist(),
          C_fF_after_spatial_symmetrization=np.array(cm,dtype=float).tolist(),
          raw_mirror_max_over_largest_element=float(mirror),C0_fF=c0,ideal_uniform_length_scale=scale,
          design_ground_shunts_fF=shunt.tolist(),couplings_MHz=k.tolist(), u_MHz=h[0,1],v_MHz=h[0,2],
          w_MHz=w.tolist(),reference_frequency_MHz=5000., mean_w_design_target_MHz=R2)

def rankmod(a,p):
    """Finite-field row reduction; Python integers prevent overflow."""
    a=[[int(x)%p for x in row] for row in a]
    k=0
    for j in range(len(a[0])):
        pivot=next((i for i in range(k,len(a)) if a[i][j]),None)
        if pivot is None: continue
        a[k],a[pivot]=a[pivot],a[k]
        inv=pow(a[k][j],-1,p)
        a[k]=[v*inv%p for v in a[k]]
        for i in range(k+1,len(a)):
            m=a[i][j]
            if m: a[i]=[(u-m*v)%p for u,v in zip(a[i],a[k])]
        k+=1
        if k==len(a): break
    return k

def certificate(ratio,compensated):
    """Exact rational-decimal circuit over Q(sqrt(3)); full rank modulo a split prime
    proves a nonzero characteristic-zero minor.  Absence requires full rank, not
    rank deficiency modulo a prime. The compensated upper bound uses an explicit state.
    This certifies the input circuit obtained from the discretization, not a fabricated chip.
    """
    # All are prime; an input denominator divisible by one is skipped.
    for p,r in [(13,4),(23,7),(37,15),(73,21),(97,10),(1009,149)]:
        if (r*r-3)%p: continue
        try:
            field=lambda f:(f.numerator*pow(f.denominator,-1,p)*pow(r,-1,p))%p
            k=np.array([[field(q) for q in row] for row in ratio],dtype=object)
        except ValueError: continue
        h=np.diag(np.array([-1,0,1],dtype=object))+(0 if compensated else k[:3,:3])
        w=k[:3,3];g=[2,1,-2]
        L=[];R=[]
        for i,j in BASIS:
            x=np.zeros((3,3),dtype=object);x[i,j]=x[j,i]=1
            y=h@x+x@h+np.diag(np.array(g,dtype=object)*np.diag(x))
            L.append([int(y[t])%p for t in BASIS]);R.append([int(t)%p for t in x@w])
        L=np.array(L,dtype=object).T;R=np.array(R,dtype=object).T
        stack=[R]
        for _ in range(5): stack.append((stack[-1]@L)%p)
        rho=rankmod(np.vstack(stack),p)
        if (not compensated and rho==6) or (compensated and rho==5):
            return dict(exact_rank=rho, dark_count=6-rho,prime=p,sqrt3_mod_prime=r,
                        field="Q(sqrt(3)) for the serialized discretized C",dark_energies=[0.] if compensated else [])
    raise ArithmeticError("No full-rank minor certified by these primes; inconclusive (not evidence of a BIC).")

def wave(h,w,n,step=.25,tmax=65.,end=False):
    """Independent two-particle unitary evolution in a 3+n site model, initial |33>."""
    m=n+3
    H1=diags([np.full(m-1,2.),np.zeros(m),np.full(m-1,2.)],[-1,0,1],format='lil')
    H1[:3,:3]=h; H1[3,:3]=w; H1[:3,3]=w
    H1=H1.tocsr()
    H=kron(H1,eye(m),format='csr')+kron(eye(m),H1,format='csr')
    beta=2*max(np.asarray(abs(H1).sum(axis=1)).ravel())+max(abs(G))
    interaction=np.zeros(m*m); interaction[[i*(m+1) for i in range(3)]]=G
    H=(H+diags(interaction,format='csr'))/beta
    ids=np.array([i*m+j for i in range(3) for j in range(3)])
    initial=np.zeros(m*m); initial[2*(m+1)]=1.
    t=(np.array([tmax]) if end else np.arange(0,tmax+step/2,step))
    nk=math.ceil(beta*tmax)+95
    a=np.empty((nk,len(ids)));prev=initial;cur=H@prev;a[0]=prev[ids];a[1]=cur[ids]
    for j in range(2,nk):
        following=2*(H@cur)-prev;prev,cur=cur,following;a[j]=cur[ids]
    orders=np.arange(nk)
    coef=(2.-(orders==0))*((-1j)**orders)*jv(orders[None,:],beta*t[:,None])
    amps=coef@a
    tail=float(np.max(abs(coef[:,-20:]@a[-20:])))
    if tail>1e-10: raise ArithmeticError("Chebyshev truncation larger than requested.")
    return t,amps,tail

def run(input_file,out,time=False,ports=False):
    raw=input_file.read_bytes()
    c=canonical(json.loads(raw,parse_float=Decimal));h,w,q,report=circuit(c)
    out.mkdir(parents=True,exist_ok=True)
    data=dict(source_matrix_sha256=hashlib.sha256(raw).hexdigest(),circuit=report,cases={})
    for tag,ideal in [('native',False),('ideally_canceled',True)]:
        H=(np.diag(np.diag(h)) if ideal else h)
        edge=min(float(np.linalg.eigvalsh(2*J*np.eye(3)+sign*H-np.outer(w,w)/J).min()) for sign in (-1,1))
        if edge<=0: raise ValueError("Single-particle band-edge assumption fails; continuum propagator must include bound states.")
        observable=np.column_stack((w,H@w,H@H@w)); one=float(np.linalg.svd(observable,compute_uv=False)[-1])
        if one<1e-9: raise ValueError("Single-photon cyclicity not established.")
        item=dict(h_MHz=H.tolist(),w_MHz=w.tolist(), onsite_Kerr_MHz=G.tolist(),lead_hopping_MHz=J,
                  one_particle_edge_margin_MHz=edge, single_particle_cyclic_smin=one,
                  direct_dark_certificate=certificate(q,ideal))
        if time:
            t,x,e=wave(H,w,300)
            _,y,f=wave(H,w,330)
            err=float(np.max(abs(x-y)))
            if err>1e-8: raise ArithmeticError("Length test failed.")
            pop=(abs(x)**2).sum(axis=1)
            np.savetxt(out/(tag+"_retention.csv"),np.column_stack((t,t/(2*np.pi),pop)),delimiter=',',header='t_hbar_per_Delta,time_us,P_both_core',comments='')
            item['unitary_dynamics']=dict(time_us=float(t[-1]/(2*np.pi)),both_core_fraction=float(pop[-1]),
                          lead_300_vs_330_max_abs_core_amplitude=err,chebyshev_tail=max(e,f))
        if ports:
            from ports import port_run
            item['scattering']=port_run(H,w,out,tag)
            if item['scattering']['dark_count']!=item['direct_dark_certificate']['dark_count']:
                raise ArithmeticError('Strict model and available-data numerical rank disagree; do not use the plot as an identification.')
        data['cases'][tag]=item
    (out/'circuit_result.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:[v['direct_dark_certificate']['dark_count'],v.get('unitary_dynamics',{}).get('both_core_fraction'),v.get('scattering',{}).get('sigma6_relative')] for k,v in data['cases'].items()}))
    return data

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('matrix',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--dynamics',action='store_true',help='evolve both cases with 300/330-site explicit leads')
    p.add_argument('--ports',action='store_true',help='generate and decode brand-new synthetic complex port records')
    a=p.parse_args();run(a.matrix,a.output,a.dynamics,a.ports)


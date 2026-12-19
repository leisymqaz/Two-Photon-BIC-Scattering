"""Blind receiver tests of finite, normalized packets; never a strict BIC detector.
The connected source is made by an independent calculation in archive/bus_phase.py.
Pass npz arrays to packet_mc. No pole fitting and no estimated rank.
"""
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
import csv,sys
here=Path(__file__).resolve().parent
def cn(rng,shape):return (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2.)
def gate(Y):
    # Y: (trials, frequencies per wing, side, 3, 3), no labels or true centers.
    A=Y[...,1,1]*(Y[...,0,0]*Y[...,2,2]-Y[...,0,2]*Y[...,2,0])
    D=np.linalg.det(Y)
    C=D/A
    median=lambda x: np.median(x,axis=1)
    phase=lambda x: median(np.cos(np.angle(x[:,:,1]*x[:,:,0].conj())))
    cos=phase(C); dc=phase(D)
    absC=np.abs(C)
    m=np.exp(median(.5*np.log(absC[:,:,1]*absC[:,:,0])))
    r=np.exp(median(np.log(absC[:,:,1]/absC[:,:,0])))
    # Rule fixed on independent theory pilot; it describes a pattern, not existence.
    classify=lambda c: np.select([(c<-.5)&(m>.02)&(r>.5)&(r<2),(c>.2)&(m<.02)],[1,-1],default=0)
    ans=classify(cos)
    return dict(call=ans,rawdet=classify(dc),ungated_phase=np.sign(-cos),phase_only=np.select([cos<-.5,cos>.2],[1,-1],default=0),amp_only=np.sign(m-.02),cos=cos,m=m,r=r,dcos=dc)
def counts(v,pref=''):
    return {pref+s:int((v==key).sum())for key,s in [(1,'L'),(-1,'Q'),(0,'R')]}
def one_run(raw,offsets,seed,count=2000,pairs=5,sigma=3e-5,mode='cal',center=.001,with_raw=False):
    rng=np.random.default_rng(seed)
    bias=rng.uniform(-center,center,(count,1))
    wings=np.linspace(-.001,.001,pairs)[None] if pairs>1 else 0.
    step=.008+wings+rng.uniform(-.00025,.00025,(count,1))
    x=np.stack([bias-step,bias+step],axis=2)
    assert x.min()>=offsets.min() and x.max()<=offsets.max()
    S=CubicSpline(offsets,raw,axis=0)(x)
    t=(x-bias[...,None])[:,:,:,None,None]/.008
    # Gains and phases may change independently at every total energy.
    m,n=S.shape[:2]
    row=np.exp(.06*cn(rng,(m,n,2,3,1))+1j*.3*rng.normal(size=(m,n,2,3,1)))
    col=np.exp(.06*cn(rng,(m,n,2,1,3))+1j*.3*rng.normal(size=(m,n,2,1,3)))
    # Additive error has a shared scan offset, slope, and a white part.
    # E|N|^2=sigma^2 at t=+/-1. Independent matrices for each nuisance.
    coh=lambda:cn(rng,(m,1,1,3,3))
    U,V,B,H=coh(),coh(),coh(),coh()
    Z=cn(rng,S.shape)
    residual={'white':0,'same':0,'cal':1,'stress':10,'stress30':30}[mode]
    A=row*col*S*(1+residual*(3e-4*U+1.e-4*t*V))
    if mode=='white': R=Z
    elif mode=='same':R=.7*B+np.sqrt(.51)*Z
    else:R=.7*B+.25*t*H+np.sqrt(.4475)*Z
    Y=A+sigma*R
    ans=gate(Y)
    P=counts(ans['call'])
    for k in ['rawdet','ungated_phase','phase_only','amp_only']:P.update(counts(ans[k],k+'_'))
    P.update({'rms_entry':np.sqrt(np.mean(abs(S)**2)),'rms_add':sigma*np.sqrt(np.mean(abs(R)**2)),'rms_nonsep':np.sqrt(np.mean(abs(A-row*col*S)**2))})
    for k in ['cos','m','r','dcos']:
        P.update({k+'_'+a:b for a,b in zip(['025','500','975'],np.quantile(ans[k],[.025,.5,.975]))})
    if with_raw:return P,dict(hidden_center=bias[:,0],x=x,ideal=S,received=Y,**ans)
    return P
def write(path,rows):
    with open(path,'w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def packet_mc(name='bus_packets',N=2048,seed0=9213773,smoke=False):
    z=np.load(here/'archive'/(name+'.npz'))
    rows=[]
    for gi,g in enumerate(z['gamma']):
        settings=[(5,3e-5,'cal',.001)]
        if np.isclose(g,.0005) or np.isclose(g,0.):
            settings+=[(5,s,'cal',.001) for s in [0.,1e-5,1e-4,3e-4]]+[(5,3.e-5,m,.001) for m in ['white','same','stress','stress30']]+[(1,3e-5,'cal',.001),(5,3e-5,'cal',.0025)]
        for j,(p,s,mode,center) in enumerate(settings):
            if smoke and (not np.isclose(g,.0005) or j not in (0,3,7,9)):continue
            for k,g1 in enumerate(z['g1']):
                seed=seed0+gi*10000+j*100+k
                row=dict(gamma=g,g1=g1,noise=s,mode=mode,pairs=p,center_pm=center,trials=N,seed=seed)
                sample=not smoke and j==0 and np.isclose(g,.0005)
                out=one_run(z['M'][gi,:,k],z['offsets'],seed,N,p,s,mode,center,with_raw=sample)
                if sample:
                    out,tmp=out
                    np.savez_compressed(here/'results'/f'{name}_example{k}.npz',**{k:x[:8]for k,x in tmp.items()})
                row.update(out)
                rows.append(row)
                if smoke or (j==0 and np.isclose(g,.0005)):
                    print(g,g1,s,mode,p,'calls',row['L'],row['Q'],row['R'],'raw det',row['rawdet_L'],row['rawdet_Q'],'phase',row['phase_only_L'],row['phase_only_Q'],'amp',row['amp_only_L'],flush=True)
    write(here/'results'/(name+('_pilot'if smoke else '')+'.csv'),rows)
if __name__=='__main__':
    if '--pilot'in sys.argv:packet_mc(N=1000,seed0=44607,smoke=True)
    else:packet_mc(name=sys.argv[1]if len(sys.argv)>1 else 'bus_packets')

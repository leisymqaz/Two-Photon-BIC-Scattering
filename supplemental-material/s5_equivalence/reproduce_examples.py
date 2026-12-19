"""D08.5 SI Figs. S3 and S4, independently replayed from the published parameters."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
from scipy.sparse import diags
from scipy.special import jv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'s4_spectrum'))
from common import symmetric, geometry, G0, relative
import blind

J=2.
FIT=np.array([-3.31,-2.21,-1.92,-1.47,-.92,-.61,-.28,.13,.31,.72,1.14,1.56,2.12,2.61,3.56,4.32])
TEST=np.array([-3.52,-1.82,-.48,.21,.91,1.67,3.78])
TOTALS=np.r_[FIT,TEST]


def write(path,rows,names):
    np.savetxt(path,np.array(rows),delimiter=',',header=','.join(names),comments='')


def active(h,w,g):
    a,b=geometry(h,w)
    s,ij=symmetric(len(w))
    v=np.diag([g[i] if i==j else 0. for i,j in ij])
    return a,b,v,s,ij


def endpoint(h,w,x):
    k=np.arccos(x/(2*J))
    n=len(w)
    kkt=np.block([[x*np.eye(n)-h,-w[:,None]],[w[None,:],np.array([[-J*np.exp(1j*k)]])]])
    ans=np.linalg.solve(kkt,np.r_[w,J*np.exp(-1j*k)])
    return ans[-1],ans[:-1]/np.sqrt(2*np.pi*2*J*np.sin(k))


def cols(E,x,h,w):
    s,_=symmetric(len(w))
    return np.stack([np.sqrt(2)*s.T@np.kron(endpoint(h,w,q)[1],endpoint(h,w,E-q)[1]) for q in x],axis=1)


def splits(E,h,w,selected):
    lo,hi=max(-2*J,E-2*J),min(2*J,E+2*J)
    u,v=lo+(hi-lo)*np.linspace(.09,.43,7),lo+(hi-lo)*np.linspace(.11,.45,7)
    a,b=cols(E,u,h,w),cols(E,v,h,w)
    if selected:
        from itertools import combinations
        def best(matrix):
            j=max(combinations(range(7),selected),key=lambda i:np.linalg.svd(matrix[:,i],compute_uv=False)[-1])
            return matrix[:,j]
        a,b=best(a),best(b)
    return u,v,a,b


def model_data(h,w,selected=0,order=480):
    return [(e,*splits(e,h,w,selected),G0(h,w,e,J,order)) for e in TOTALS]


def connected(m,v):
    e,u,w,inc,ext,gr=m
    return -2j*np.pi*ext.T@np.linalg.solve(np.eye(len(v))-v@gr,v)@inc


def projected_levels(a,b,v):
    e,u=np.linalg.eigh(a+v)
    data={}
    for k in np.unique(np.round(e,10)):
        x=u[:,np.abs(e-k)<1e-8]
        mats=b.T@x
        rank=np.linalg.matrix_rank(mats,tol=1e-9)
        data[float(k)]=(x.shape[1]-rank,int(rank),mats@mats.T)
    return data


def histories(out):
    # Sparse Chebyshev recurrence on symmetric pair amplitude matrices.
    n=303
    kin=diags([np.r_[np.zeros(3),np.full(299,J)],
               np.r_[-1.,0.,1.,np.zeros(300)],
               np.r_[np.zeros(3),np.full(299,J)]],[-1,0,1],shape=(n,n)).tolil()
    kin[:3,3]=np.ones((3,1))/np.sqrt(3);kin[3,:3]=np.ones((1,3))/np.sqrt(3)
    kin=kin.tocsr()
    t=np.linspace(0,65,651);k=np.arange(745)
    coeff=(2*(-1j)**k)[:,None]*jv(k[:,None],10*t)
    coeff[0]*=.5
    all_meta=[]
    s,ij=symmetric(3)
    for label,g3,e in [('A',-2.,0.),('B',-1.,1.),('C',0.,None)]:
        g=np.array([2.,1.,g3])
        def action(x):
            y=kin@x+(kin@x.T).T
            d=np.arange(3)
            y[d,d]+=g*x[d,d]
            return y/10
        f=np.zeros((n,n));f[2,2]=1
        prev=f;cur=action(f)
        store=[prev[:3,:3].reshape(-1).copy(),cur[:3,:3].reshape(-1).copy()]
        for _ in range(2,745):
            prev,cur=cur,2*action(cur)-prev
            store.append(cur[:3,:3].reshape(-1).copy())
        wave=(s.T@np.array(store).T)@coeff
        pop=abs(wave.T)**2
        ret=wave[5].real
        diff=pop[:,2]-pop[:,4]
        assert abs(pop[-1].sum()-(.25 if e is not None else 0))<.01
        write(out/f'S3_{label}_time.csv',np.column_stack([t,pop,pop.sum(axis=1),diff,ret]),
              ['time',*[f'P{i+1}{j+1}' for i,j in ij],'Ppair','P13_minus_P23','Re_return_33'])
        all_meta.append({'case':label,'dark_energy':e,'terminal_pair_probability':float(pop[-1].sum())})
    return all_meta


def equal_trace(out):
    h=np.diag([-1.,0.,.5,1.])
    p=(np.sqrt(11)-2)/7;q=1-3*p
    w=np.sqrt([p,p,p,q])
    a,b,v0,s,ij=active(h,w,[1,-1,-.75,-2.5]);v1=active(h,w,[1.5,.25,-1.5,-3])[2]
    v=(v0,v1)
    aobs=model_data(h,w)
    pole=[projected_levels(a,b,vi) for vi in v]
    assert [e for e,(d,r,m) in pole[0].items() if d]==[-1]
    assert [e for e,(d,r,m) in pole[1].items() if d]==[-.5]
    pole_rows=[]
    for e,n in pole[0].items():
        m=pole[1][e]
        assert n[1]==m[1] and abs(np.trace(n[2])-np.trace(m[2]))<1e-12
        pole_rows.append([e,n[1],np.trace(n[2]),np.linalg.norm(n[2]-m[2])])
    assert abs(next(x[-1] for x in pole_rows if x[0]==-1)-.820065)<6e-7
    write(out/'S3_equal_trace_poles.csv',pole_rows,['energy','visible_rank','common_trace','residue_frobenius_difference'])
    raw=[np.array([connected(m,vi) for m in aobs]) for vi in v]
    diff=[relative(y,x) for x,y in zip(*raw)]
    assert abs(diff[19]-.978652)<8e-7,diff[19]
    write(out/'S3_equal_trace_amplitudes.csv',np.column_stack((TOTALS,[int(i<16) for i in range(23)],diff)),
          ['energy','fit_node','relative_S2c_difference'])
    x=np.r_[2*J*np.cos((np.arange(24)+.37)*np.pi/24),2*J*np.cos((np.arange(9)+.68)*np.pi/9)]
    r=np.array([endpoint(h,w,u)[0] for u in x]); split=np.array([(m[1],m[2]) for m in aobs])
    reports=[]
    for name,rb,expected in zip(('R','S'),raw,(-1.,-.5)):
        f=out/f'S3_{name}_raw.npz'
        np.savez_compressed(f,J=J,x=x,r=r,x_fit_count=24,E=TOTALS,E_fit_count=16,split=split,S2c=rb)
        d=blind.decode(f)
        assert d['one_particle']['degree']==4 and d['visible_order']==9 and d['total_dark']==1
        assert abs(d['dark_steps'][0]['energy']-expected)<1e-6
        reports.append({'model':name,'dark_energy':d['dark_steps'][0]['energy'],
                        'relative_heldout_max':d['max_heldout_relative_S2c']})
    return {'at_0p21_relative_S2c_difference':diff[19],'blind':reports}


def perturbations(out):
    h=np.array([[.43,1,1],[1,-1,0],[1,0,1.]])
    w=np.array([.5,0.,0.])
    a,b,v,s,ij=active(h,w,[1,2,-2])
    d=np.array([0,0,0,.5,-1/np.sqrt(2),.5])
    proj=np.outer(d,d)
    assert np.linalg.norm((a+v)@d)<1e-12 and np.linalg.norm(b.T@d)<1e-12
    assert np.linalg.norm((a+v+.23*proj)@d-.23*d)<1e-12
    aobs=model_data(h,w,selected=3)
    diff=[relative(connected(m,v),connected(m,v+.23*proj)) for m in aobs]
    assert max(diff)<1e-12
    write(out/'S4_projector_invariance.csv',np.column_stack((TOTALS,diff)),['energy','relative_S2c_difference'])
    h=np.array([[.43,1,1],[1,-.69,.126],[1,.126,1.38]])
    a,b,v,s,ij=active(h,w,[.71,2.07,-2.07])
    aobs=model_data(h,w,order=480)
    refs=[connected(m,v) for m in aobs]
    rows=[]
    for g in np.r_[-np.geomspace(1e-6,10**-1.5,12),np.geomspace(1e-6,10**-1.5,12)]:
        z=v.copy()
        z[-1,-1]+=g
        target=.438+g/4
        ev,u=np.linalg.eigh(a+z); k=np.argmin(abs(ev-target))
        residue=float(np.linalg.norm(b.T@u[:,k])**2)
        maximum=max(relative(connected(m,z),r) for m,r in zip(aobs,refs))
        rows.append([g,ev[k],residue,maximum])
    assert abs(rows[12][2]/1.29e-13-1)<.025,rows[12]
    assert abs(rows[12][3]/6.06e-6-1)<.02,rows[12]
    write(out/'S4_detuning.csv',rows,['delta_g3','perturbed_energy','residue_trace','relative_S2c_max'])
    return {'projector_energy_shift':.23,'projector_scattering_relative_max':max(diff),
            'positive_detuning_1e_6':rows[12]}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('s5_examples_out'))
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    result={'s3_histories':histories(a.output),'s3_trace_comparison':equal_trace(a.output),
            's4_perturbations':perturbations(a.output)}
    (a.output/'examples_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()

"""Standalone S4 five-mode replication using the manuscript's finite sample counts.
The source builds synthetic observations. decode() sees only a single raw NPZ.
"""
from pathlib import Path
import argparse, json
import numpy as np
from common import symmetric, G0, geometry
from blind import decode

def model():
    return np.diag([-2.,-1.,0.,1.,2.]),np.ones(5)/np.sqrt(5),[2,1,-2,1,-1],2.

def forward(path):
    h,w,g,J=model();S,pairs=symmetric(len(w))
    V=np.diag([g[i] if i==j else 0. for i,j in pairs])
    def endpoint(x):
        k=np.arccos(x/(2*J))
        mat=np.block([[x*np.eye(len(w))-h,-w[:,None]],[w[None,:],np.array([[-J*np.exp(1j*k)]])]])
        ans=np.linalg.solve(mat,np.r_[w,J*np.exp(-1j*k)])
        return ans[-1],ans[:-1]/np.sqrt(2*np.pi*2*J*np.sin(k))
    def products(E,xs):
        return np.stack([np.sqrt(2)*S.T@np.kron(endpoint(x)[1],endpoint(E-x)[1]) for x in xs],axis=1)
    xs=np.r_[2*J*np.cos((np.arange(10)+.37)*np.pi/10),2*J*np.cos((np.arange(9)+.68)*np.pi/9)]
    fit=np.sort(np.r_[[-3.31,-2.21,-1.92,-1.47,-.92,-.61,-.28,.13,.31,.72,1.14,1.56,2.12,2.61,3.56,4.32],[-2.69,-1.25,.86,1.79,2.79]])
    E=np.r_[fit,[-3.52,-1.82,-.48,.21,.91,1.67,3.78]]
    splits=[];obs=[]
    for t in E:
        lo,hi=max(-2*J,t-2*J),min(2*J,t+2*J)
        u=lo+(hi-lo)*np.linspace(.09,.43,5);v=lo+(hi-lo)*np.linspace(.11,.45,5)
        assert np.min(abs(u[:,None]-v[None,:]))>0.
        M=G0(h,w,t,J,480)
        T=np.linalg.solve(np.eye(len(V))-V@M,V)
        obs.append(-2j*np.pi*products(t,v).T@T@products(t,u));splits.append((u,v))
    np.savez_compressed(path,J=J,x=xs,r=np.array([endpoint(x)[0] for x in xs]),
        x_fit_count=10,E=E,E_fit_count=21,split=np.array(splits),S2c=np.array(obs))

def known_site_oracle():
    h,w,g,J=model();S,pairs=symmetric(len(w)); A,B=geometry(h,w)
    H=A+np.diag([g[i] if i==j else 0. for i,j in pairs])
    E,U=np.linalg.eigh(H);ans=[]
    for e in np.unique(np.round(E,11)):
        space=U[:,abs(E-e)<1e-8]; n=space.shape[1]-np.linalg.matrix_rank(B.T@space,tol=1e-9)
        if n:ans.append((float(e),int(n)))
    return ans

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('five_mode_results'))
    args=p.parse_args();o=args.output.resolve();o.mkdir(parents=True,exist_ok=True)
    raw=o/'synthetic_five_mode.npz';forward(raw)
    # No site parameters or oracle results are supplied to decode().
    data=decode(raw); oracle=known_site_oracle()
    assert data['one_particle']['degree']==5 and data['visible_order']==13 and data['total_dark']==2
    energies=[(r['energy'],r['multiplicity']) for r in data['dark_steps']]
    assert len(oracle)==len(energies)==2
    for (x,m),(y,n) in zip(energies,oracle): assert abs(x-y)<1e-7 and m==n==1
    assert data['raw_kernel_shape_per_energy']==[5,5] and data['S2_fit_energies']==21 and data['S2_holdout_energies']==7
    assert data['one_particle']['fit_samples']==10 and data['one_particle']['holdout_samples']==9
    assert data['one_particle']['max_abs_r_holdout_error']<1e-8 and data['max_heldout_relative_S2c']<1e-7
    (o/'five_mode_summary.json').write_text(json.dumps({'source':'independent reconstruction of D08.5 S4 five-mode example; synthetic input','site_space_oracle':oracle,'blind':data},indent=2,allow_nan=False)+'\n')
    print('Blind dark steps',energies,'; diagonalization',oracle,'; visible order',data['visible_order'])
    print('Held-out absolute S1 / relative S2c / relative G:',data['one_particle']['max_abs_r_holdout_error'],data['max_heldout_relative_S2c'],data['max_heldout_relative_F'])
if __name__=='__main__':main()

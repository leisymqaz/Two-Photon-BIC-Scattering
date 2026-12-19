"""Reproduce the numerical evidence for D08.5 Fig. 2, Delta=1.
Use --full for fresh 480/320 quadrature on all 650 detunings in (d).
Input NPZ files contain synthetic (not experimental) scattering amplitudes.
"""
from pathlib import Path
import argparse, csv, json, itertools
import numpy as np
from blind import decode, single_calibration, shell, realize, surface, single, reflect
from common import symmetric, geometry, G0
from generate import TRUTH, synthesize
ROOT = Path(__file__).resolve().parent
E0=17/50
KERR = [-1.,-.8,-1.2,-.98,-1.001,-.999]

def direct(h,w,g):
    S,pairs=symmetric(len(w))
    A,B=geometry(h,w)
    H=A+np.diag([g[i] if i==j else 0. for i,j in pairs])
    vals,V=np.linalg.eigh(H)
    at=V[:,np.abs(vals-E0)<1e-9]
    rank=int(np.linalg.matrix_rank(B.T@at,tol=1e-9))
    nfree=int(np.sum(np.abs(np.linalg.eigvalsh(A)-E0)<1e-9))
    return H,B,nfree,at.shape[1],rank

def read_and_fit(path):
    with np.load(path,allow_pickle=False) as d:
        J=float(d['J']); nx=int(d['x_fit_count']); ne=int(d['E_fit_count'])
        h,w,_=single_calibration(d['x'][:nx],d['r'][:nx],J)
        A,B=geometry(h,w)
        E=d['E'][:ne]
        F=[shell(h,w,t,J,p,A,B)[0](o)
           for t,p,o in zip(E,d['split'][:ne],d['S2c'][:ne])]
        pred,info=realize(E,F)
    return h,w,A,B,pred

def local_eigs(h,w,A,B,predictors,delta):
    # Incoming fractions 5--7 of the seven input grid, on the local energy shell.
    E=E0+float(delta); J=1.5; frac=np.linspace(.09,.43,7)[-3:]
    nodes=E-3+(6-E)*frac
    S,_=symmetric(3)
    wave=lambda z,h,w: np.sqrt(-surface(z,J).imag/np.pi)*(single(h,w,z,J)@w)
    U=np.stack([S.T@np.kron(wave(x,h,w),wave(E-x,h,w)) for x in nodes],axis=1)
    G=G0(h,w,E,J,320)
    H=B.T@G@B; sig=B.T@(E*np.eye(6)-A-np.linalg.inv(G))@B
    c=B.T@np.linalg.solve(G,U); d=B.T@np.linalg.solve(G.conj().T,U)
    q=lambda z: np.linalg.eigvalsh((z+z.conj().T)/2)
    fitted=[]
    for pred in predictors:
        F=pred(E); K=np.linalg.solve(np.eye(3)-F@sig,F)
        fitted.append(q(2*d.conj().T@(K-H)@c))
    # Independent site-basis forward calculation; this is not used by the blind fit.
    h0,w0,_=TRUTH['p0']; idx=[0,3,5]
    refG=G0(h0,w0,E,J,480)[np.ix_(idx,idx)]
    V=np.stack([wave(x,h0,w0)*wave(E-x,h0,w0) for x in nodes],axis=1)
    ref=[q(2*V.conj().T@np.linalg.solve(np.diag([1/g,-1.,-1.])-refG,V))
         for g in (-1.,-.999)]
    return np.asarray(ref),np.asarray(fitted)

def write_table(path, rows):
    with path.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=Path('fig2_results'))
    ap.add_argument('--full',action='store_true',help='rerun all 650 detunings (default: 16)')
    ap.add_argument('--regenerate',action='store_true',help='re-synthesize the six raw clean scattering records and compare against the bundled records')
    args=ap.parse_args()
    out=args.output.resolve();out.mkdir(exist_ok=True,parents=True)
    raw=ROOT/'raw_3mode'; ref=ROOT/'reference'
    curves=np.genfromtxt(ref/'C_boundary_count.csv',delimiter=',',names=True)
    summary={'unit':'Delta=1','synthetic':True,'forward_synthesis_requested':bool(args.regenerate)}
    if args.regenerate:
        regenerated=out/'regenerated_input';regenerated.mkdir(exist_ok=True)
        errors={}
        for i in range(6):
            tag=f'p{i}';p=regenerated/f'{tag}.npz'
            synthesize(*TRUTH[tag],p)
            with np.load(p,allow_pickle=False) as a,np.load(raw/p.name,allow_pickle=False) as b:
                for k in ('J','x','E','split','x_fit_count','E_fit_count'): np.testing.assert_allclose(a[k],b[k],rtol=1e-14,atol=1e-14)
                er=float(np.max(np.abs(a['r']-b['r'])));e2=float(np.linalg.norm(a['S2c']-b['S2c'])/np.linalg.norm(b['S2c']))
                assert er<1e-10 and e2<1e-9,(tag,er,e2)
                errors[tag]={'max_abs_S1':er,'relative_S2c_all_samples':e2}
        summary['forward_vs_archive']=errors;raw=regenerated
    fits={};samples=[];check_rows=[];detail={}
    for i,g in enumerate(KERR):
        tag=f'p{i}'
        row=decode(raw/f'{tag}.npz')
        assert row['one_particle']['fit_samples']==24 and row['one_particle']['holdout_samples']==9
        assert row['S2_fit_energies']==16 and row['S2_holdout_energies']==7 and row['raw_kernel_shape_per_energy']==[7,7]
        assert row['one_particle']['max_abs_r_holdout_error']<1e-10 and row['max_heldout_relative_S2c']<1e-9
        assert row['visible_order']==(5 if i==0 else 6) and row['total_dark']==int(i==0)
        if i==0: assert abs(row['dark_steps'][0]['energy']-E0)<1e-8
        H,B,nfree,ndegen,nvis=direct(*TRUTH[tag])
        assert (nfree,nvis)==(1,2) and ndegen-nvis==row['total_dark']
        h,w,A,B,pred=read_and_fit(raw/f'{tag}.npz')
        def count(x):
            F=pred(x);G0bare=B.T@np.linalg.solve(x*np.eye(len(A))-A,B)
            D=F-G0bare
            return int(np.count_nonzero(np.linalg.eigvalsh((D+D.T)/2)>0))
        # t is excluded at the pole; local counts are one-sided quantities.
        left,right=count(E0-1e-4),count(E0+1e-4)
        assert left==count(E0-1e-5)==count(E0-5e-5) and right==count(E0+1e-5)==count(E0+5e-5)
        assert nfree+right-left-nvis==row['total_dark']
        check_rows.append(dict(g1=g,free_multiplicity=nfree,visible_order=row['visible_order'],visible_rank_at_E0=nvis,left=left,right=right,N_BIC=row['total_dark'],direct_multiplicity=ndegen,recovered_E=row['dark_steps'][0]['energy'] if i==0 else '',heldout_S2c_max_rel=row['max_heldout_relative_S2c'],sigma6_over_sigma1=row['singular'][5]))
        if i in (0,5):
            fits[i]=(h,w,A,B,pred)
            xx=curves[curves.dtype.names[0]];yy=curves[curves.dtype.names[1 if i==0 else 2]]
            got=[count(v) if np.isfinite(y) else np.nan for v,y in zip(xx,yy)]
            np.testing.assert_array_equal(got,yy) # checks every finite plot point
            samples.append(got)
        detail[tag]=row
    # Panel A: three constituent two-photon amplitudes cancel exactly, up to floating arithmetic.
    hh,ww,_=TRUTH['p0']; S,_=symmetric(3)
    refA=np.genfromtxt(ref/'A_eigenstates.csv',delimiter=',',names=True)
    Xmat=np.array([[-6.,4.,1.],[4.,2.,-3.],[1.,-3.,1.]])
    X1=Xmat.copy();X1[2,:]=0;X1[:,2]=0
    X3=np.diag([0.,0.,Xmat[2,2]])
    X2=Xmat-X1-X3
    Q=np.stack([S.T@u.ravel() for u in (X1,X2,X3)],axis=1)
    np.testing.assert_allclose(Q,np.stack([refA[k] for k in refA.dtype.names[:3]],axis=1),atol=1e-13)
    X=(S@Q.sum(axis=1)).reshape(3,3)
    H0,B,_,_,_=direct(*TRUTH['p0']);H5,_,_,_,_=direct(*TRUTH['p5'])
    assert np.allclose(X@ww,0) and np.allclose(H0@Q,E0*Q)
    vv=np.stack([(S@Q[:,i]).reshape(3,3)@ww*2 for i in range(3)])
    np.testing.assert_allclose(vv,[[-1,3,0],[1,-3,-1],[0,0,1]],atol=1e-13)
    vals,vecs=np.linalg.eigh(H5);idx=np.argmax(abs(vecs.T@Q[:,0]))
    v=vecs[:,idx]*np.sign(vecs[:,idx]@Q[:,0])
    np.testing.assert_allclose(v,refA[refA.dtype.names[-1]],atol=1e-12)
    summary['A']={'E0':E0,'energy_shift_of_X1prime':float(vals[idx]-E0),'two_times_contact_rows':vv.tolist()}
    # Panel B: emit the entire held-out complex 7 x 7 matrix in row-output, column-input order.
    with np.load(raw/'p0.npz',allow_pickle=False) as z:
        j=int(np.flatnonzero(z['E']==3.78)[0]); assert j>=int(z['E_fit_count'])
        obs=z['S2c'][j];h,w,A,B,p=fits[0]
        prediction=shell(h,w,3.78,1.5,z['split'][j],A,B)[1](p(3.78))
        Berr=float(np.linalg.norm(prediction-obs)/np.linalg.norm(obs));assert Berr<1e-9
        write_table(out/'B_heldout_kernel.csv',[dict(output_index=i+1,input_index=k+1,output_lower=z['split'][j,1,i],input_lower=z['split'][j,0,k],real=obs[i,k].real,imag=obs[i,k].imag) for i,k in itertools.product(range(7),repeat=2)])
        write_table(out/'B_reflections.csv',[dict(x=x,is_fit=int(i<24),real=y.real,imag=y.imag) for i,(x,y) in enumerate(zip(z['x'],z['r']))])
    summary['B']={'heldout_total_energy':3.78,'relative_complex_heldout_error':Berr}
    write_table(out/'S4_six_settings.csv',check_rows)
    np.savetxt(out/'C_boundary_count.csv',np.column_stack((xx,*samples)),delimiter=',',header='E_over_Delta,I_B_g1_minus1,I_B_g1_minus0p999',comments='')
    with np.load(ref/'D_eigenvalue_sweeps.npz',allow_pickle=False) as dat:
        xs=dat['x']; indices=np.arange(len(xs)) if args.full else np.unique(np.rint(np.linspace(0,len(xs)-1,16)).astype(int))
        h,w,A,B,p=fits[0]; ps=[p,fits[5][4]]
        current=[local_eigs(h,w,A,B,ps,xs[k]) for k in indices]
        dd=np.array([r[:,-1] for r,f in current]); ff=np.array([f[:,-1] for r,f in current])
        assert max(np.max(r[:,-2]) for r,f in current)<0
        replay_error={'ref':float(np.max(abs(dd-dat['ref'][indices]))),'fit':float(np.max(abs(ff-dat['fit'][indices])))}
        # The near-zero eigenvalues are sensitive to platform rounding; enforce the physical scales, not byte identity.
        assert max(replay_error.values()) < 1e-7, replay_error
        np.savetxt(out/'D_fresh_curves.csv',np.column_stack((xs[indices],dd,ff)),header='delta,direct_minus1,direct_minus0p999,fit_minus1,fit_minus0p999',delimiter=',',comments='')
        summary['D']={'new_points':len(indices),'archived_points':len(xs),'max_abs_difference_from_archived_curves':replay_error,'max_abs_fresh_reconstruction_minus_direct':float(np.max(abs(dd-ff))),'max_abs_fresh_inset_reconstruction_minus_direct':float(np.max(abs(dd-ff)[abs(xs[indices])<=2.00001e-4]))}
    summary['S4_six_settings']=check_rows
    (out/'fig2_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2,allow_nan=False))
if __name__=='__main__': main()

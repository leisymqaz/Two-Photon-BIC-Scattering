"""Independent replay of D08.5 SI Fig. S2 and Eqs. (S36)–(S37).
All input kernels are synthetic. Fitting sees only complex port samples.
"""
from argparse import ArgumentParser
from pathlib import Path
import csv,json
import numpy as np
import sympy as sp
import blind
from common import G0, geometry, symmetric, relative

E0=.438
J=2.
W=np.array([.5,0.,0.])
H1=np.array([[.43,1.,1.],[1.,-.69,.126],[1.,.126,1.38]])
SHIFTS=[(.71,2.07,-2.07),(.71,2.07,-1.87)]


def endpoint(x):
    k=np.arccos(x/(2*J))
    s=np.linalg.solve(np.block([[x*np.eye(3)-H1,-W[:,None]],
             [W[None,:],np.array([[-J*np.exp(1j*k)]])]]),
             np.r_[W,J*np.exp(-1j*k)])
    return s[-1],s[:-1]/np.sqrt(2*np.pi*2*J*np.sin(k))


S,PAIRS=symmetric(3)


def pair_columns(E,split):
    return np.stack([np.sqrt(2)*S.T@np.kron(endpoint(x)[1],endpoint(E-x)[1]) for x in split],axis=1)


def split_grid(E):
    lo,hi=max(-2*J,E-2*J),min(2*J,E+2*J)
    return np.array([lo+(hi-lo)*np.linspace(.09,.43,7),lo+(hi-lo)*np.linspace(.11,.45,7)])


def interaction(g):
    return np.diag([g[i] if i==j else 0. for i,j in PAIRS])


def forward(E,split,g,gr):
    V=interaction(g)
    t=np.linalg.solve(np.eye(len(V))-V@gr,V)
    return -2j*np.pi*pair_columns(E,split[1]).T@t@pair_columns(E,split[0])


def exact_check():
    r=sp.Rational
    h=sp.Matrix([[r('.43'),1,1],[1,r('-.69'),r('.126')],[1,r('.126'),r('1.38')]])
    basis=sp.zeros(9,6)
    for j,(i,k) in enumerate(PAIRS):
        basis[3*i+k,j]=1 if i==k else 1/sp.sqrt(2)
        if i!=k: basis[3*k+i,j]=1/sp.sqrt(2)
    a=basis.T*(sp.kronecker_product(h,sp.eye(3))+sp.kronecker_product(sp.eye(3),h))*basis
    z=sp.Symbol('x'); e=r('.438')
    ker=sp.Matrix([0,0,0,r('1/2'),-1/sp.sqrt(2),r('1/2')])
    assert ker.dot(ker)==1 and ker[:3]==[0,0,0]
    minor=(z*sp.eye(6)-a).extract([1,2,4],[3,4,5]).det()
    assert sp.expand(minor+2*(z-e))==0
    free=(e*sp.eye(6)-a).inv()[:3,:3]
    reports=[]
    for m,g in enumerate(SHIFTS):
        c=[r(str(x)) for x in g]
        h2=a+sp.diag(c[0],0,0,c[1],0,c[2])
        assert ((h2-e*sp.eye(6))*ker==sp.zeros(6,1))==(m==0)
        # Shift the true dark eigenvalue by one in the projection-only calculation,
        # since its exact boundary projection is zero.
        regularized=h2+ker*ker.T if m==0 else h2
        vis=(e*sp.eye(6)-regularized).inv()[:3,:3]
        d=free-vis
        minor2=sp.simplify(d[:2,:2].det())
        assert d[0,0]<0 and minor2>0 and d.det()==0
        for x in [r('1/10'),r('11/10')]:
            g0=(x*sp.eye(6)-a).inv()[:3,:3];gl=(x*sp.eye(6)-h2).inv()[:3,:3]
            target=-4*sp.prod(c)*(x-e)**2/((x*sp.eye(6)-a).det()*(x*sp.eye(6)-h2).det())
            assert sp.simplify((g0-gl).det()-target)==0
        reports.append({'model':m+1,'center_leading_minors':[float(d[0,0]),float(minor2)],
                        'exact_center_rank':2,'boundary_determinant_formula':'exact at two check nodes'})
    return reports


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    train=np.array([-3.31,-2.21,-1.92,-1.47,-.92,-.61,-.28,.13,.31,.72,1.14,1.56,2.12,2.61,3.56,4.32])
    test=np.array([-3.52,-1.82,-.48,.21,.91,1.67,3.78])
    E=np.r_[train,test]
    x=np.r_[2*J*np.cos((np.arange(24)+.37)*np.pi/24),2*J*np.cos((np.arange(9)+.68)*np.pi/9)]
    ports=np.array([endpoint(xi)[0] for xi in x])
    h,w,lin=blind.single_calibration(x[:24],ports[:24],J)
    A,B=geometry(h,w)
    assert np.max(abs(blind.reflect(h,w,x[24:],J)-ports[24:]))<1e-9
    # Same blind algebra as the clean case, using S4's explicitly different orders.
    orig=blind.G0
    blind.G0=lambda h,w,E,J,nq:G0(h,w,E,J,2053)
    splits=np.array([split_grid(e) for e in E])
    try:
        ops=[blind.shell(h,w,e,J,p,A,B) for e,p in zip(E,splits)]
    finally:
        blind.G0=orig
    grams=[G0(H1,W,e,J,2401) for e in E]
    deltas=np.geomspace(1e-6,1e-5,6)
    off=np.r_[-deltas,deltas]
    gr_off=[G0(H1,W,E0+d,J,2401) for d in off]
    exact=exact_check()
    rows=[]
    for j,g in enumerate(SHIFTS):
        obs=np.array([forward(e,p,g,gr) for e,p,gr in zip(E,splits,grams)])
        raw=out/f'model_{j+1}_synthetic.npz'
        np.savez_compressed(raw,J=J,x=x,r=ports,x_fit_count=24,
                            E=E,E_fit_count=16,split=splits,S2c=obs)
        fit=np.array([op[0](y) for op,y in zip(ops[:16],obs[:16])])
        predict,meta=blind.realize(train,fit,rtol=1e-7)
        assert meta['visible_order']==[5,6][j],meta
        errors=[relative(ops[k][1](predict(E[k])),obs[k]) for k in range(16,23)]
        assert max(errors)<1e-7,errors
        def inertia(e):
            d=B.T@np.linalg.solve(e*np.eye(6)-A,B)-predict(e)
            return int(np.sum(np.linalg.eigvalsh((d+d.T)/2)<0))
        signs=[inertia(E0-.0001),inertia(E0+.0001)]
        assert signs==[[2,3],[2,2]][j],signs
        # Independent oracle is used after the fit, not by Loewner reconstruction.
        dark=blind.dark_count(A,B,predict,meta,J)
        assert dark['total_dark']==[1,0][j]
        if j==0: assert abs(dark['dark_steps'][0]['energy']-E0)<1e-6
        svals=np.array([np.linalg.svd(forward(E0+d,split_grid(E0+d),g,G),compute_uv=False)[:3]
                        for d,G in zip(off,gr_off)])
        slopes=[float(np.polyfit(np.log(deltas),np.log(v),1)[0]) for v in np.split(svals[:,2],2)]
        assert max(abs(np.array(slopes)-(1+j))) < .05,slopes
        with (out/f'model_{j+1}_sigma.csv').open('w',newline='',encoding='utf-8') as fh:
            wri=csv.writer(fh);wri.writerow(['delta','sigma1','sigma2','sigma3'])
            for d,v in zip(off,svals): wri.writerow([d,*v])
        rows.append({**exact[j],'visible_order':meta['visible_order'],
                     'I_B_left_right':signs,'dark_steps':dark['dark_steps'],
                     'heldout_S2_relative_max':max(errors),'sigma3_log_slopes':slopes})
    result={'synthetic':True,'center':E0,'quadrature_forward':2401,
            'quadrature_decode':2053,'one_photon_order':lin['degree'],'models':rows}
    (out/'regular_0438.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('regular_0438'))
    run(p.parse_args().output)

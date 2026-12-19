"""Self-contained RWA design check; only circuit.py, NumPy, and SciPy are required.
The two proposed devices are not the archived V29 geometry or a measured circuit.
No finite-band global reconstruction is tested here.
"""
from circuit import *

def twin(dev,delta):
    # Same zero-to-one Hamiltonian at different site-1 anharmonicity by
    # changing both its islands and its physical coupling capacitors.
    ec=dev['ec'].copy();ej=dev['ej'].copy();K=dev['Jc'].copy()
    z,n=levels(ec[0],ej[0],d=3)
    def F(v):
        t,_=levels(*v,d=3)
        return [t[1]-z[1],t[2]-2*t[1]-z[2]+2*z[1]-D*delta]
    sol=root(F,[ec[0]*(1-delta),ej[0]/(1-delta)],tol=1e-10)
    assert np.linalg.norm(F(sol.x))<1e-7
    ec[0],ej[0]=sol.x
    t,m=levels(*sol.x,d=3)
    K[0,:]*=n[0,1]/m[0,1];K[:,0]=K[0,:]
    C=Cconv*np.linalg.inv(np.diag(ec)+K/8)
    return dict(ec=ec,ej=ej,C=C,Jc=K)

def check(dev):
    C=dev['C']
    assert np.max(C[np.triu_indices(4,1)])<0
    assert min(C.sum(axis=1))>0
    s=build(dev,full=False,voltage=False)
    A,V=state2(s)
    B=V.copy()
    observ=np.vstack([B@np.linalg.matrix_power(A/D,i) for i in range(10)])
    S=svd(observ,compute_uv=False)
    a=s['H1']; v=np.array([0.,0.,0.,1.])
    P=svd(np.vstack([v@np.linalg.matrix_power(a/D,i)for i in range(4)]),compute_uv=False)
    y=np.array([-6/s['r'][0],np.sqrt(2)*4,np.sqrt(2),0,2/s['r'][1],-3*np.sqrt(2),0,1/s['r'][2],0,0])
    y/=np.linalg.norm(y)
    psi_ov=svd(np.vstack([A/D-.34*np.eye(10),B]),compute_uv=False)
    r=dict(E_C_MHz=dev['ec'],E_J_MHz=dev['ej'],C_fF=C,C_to_ground_fF=C.sum(axis=1),
        U_MHz=s['alpha'],r=s['r'],one_MHz=a,eigen_residual_MHz=np.linalg.norm(A@y-Es*y),
        channel_residual=np.linalg.norm(V@y),contact_observability_1=P,contact_observability_2=S,
        visibility_1=sum(P>1e-8),visibility_2=sum(S>1e-8),dark_test_at_034=psi_ov,open=diagnostics(s))
    # Copy all spectral RWA data in the declared ordering.
    r.update(pairs=s['ids'][5:],pair_MHz=A,bus_contact=V,test_state=y)
    return r

def execute(l=.7054):
    dev=design(l,'real',False)
    out={'lambda':l,'D_MHz':D,'f0_MHz':f0,'E_MHz':Es,'A':check(dev)}
    z=out['A'];assert z['visibility_1']==4 and z['visibility_2']==9
    assert z['channel_residual']<1e-13 and z['eigen_residual_MHz']<1e-7
    for tag,δ in [('plus',.2),('minus',-.2),('near',.001)]:
        data=check(twin(dev,δ))
        data['max_1p_abs_error_MHz']=np.max(abs(data['one_MHz']-z['one_MHz']))
        assert data['max_1p_abs_error_MHz']<1e-7 and data['visibility_2']==10
        out[tag]=data
    return out
if __name__=='__main__':
    d=execute()
    for label in ['A','plus','minus','near']:
        k=d[label]
        print(label,'Cmin_fF',-np.max(k['C_fF'][np.triu_indices(4,1)]),'Δ1p',k.get('max_1p_abs_error_MHz',0.),
              'Ec',k['E_C_MHz'],'Ej',k['E_J_MHz'],'U',k['U_MHz'],'vis2',k['visibility_2'],
              'bottom',k['contact_observability_2'][-2:],
              'linewidth_MHz',k['open']['radiative_linewidth_MHz'],'res',k['eigen_residual_MHz'])
    save('RWA_matched.json',d)


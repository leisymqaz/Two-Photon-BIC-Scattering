#!/usr/bin/env python3
"""Reproduce the two quantitative S6 sign-stability examples; not the noisy packet model."""
import argparse, csv, importlib.util, json
from itertools import combinations_with_replacement
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent

def port_bounds(f):
    records=[]
    for step,ref,interval in [(1e-3,2.65e-8,[0,0]),(1e-4,2.67e-10,[-1,1])]:
        pairs=[]
        for E in (-1.5-step,-1.5+step):
            phi=f.row_columns(E,f.X_IN,range(4))
            transition_den=np.diag(1/f.G_KERR)-f.pair_green_double(E,320)
            Z=phi.conj().T@np.linalg.solve(transition_den,phi)
            p,q=(Z+Z.conj().T)/2,(Z-Z.conj().T)/(2j)
            pairs.append(np.stack([np.linalg.eigvalsh(p-t*q) for t in f.PROJECTIONS]))
        eig=np.stack(pairs)
        # Matched partition arrays: pure S1 phase calibration is unitary, ||R||=1.
        r=np.sqrt(1+f.PROJECTIONS**2)*1.e-8/(2*np.pi)
        lower=(eig>r[None,:,None]).sum(axis=-1);upper=(eig>=-r[None,:,None]).sum(axis=-1)
        med=[int(np.median(lower[1]-upper[0])),int(np.median(upper[1]-lower[0]))]
        m=float(np.min(abs(eig)))
        assert np.isclose(m,ref,rtol=.002) and med==interval
        records.append(dict(candidate=-1.5,offset=step,minimum_abs_eigenvalue=m,count_interval=med))
    return records

def endpoint_gaps():
    # Models I and II of S4; B=(11,12,13), normalized symmetric states.
    h=np.array([[.43,1,1],[1,-.69,.126],[1,.126,1.38]])
    inds=list(combinations_with_replacement(range(3),2));states=[]
    for i,j in inds:
        X=np.zeros((3,3));X[i,j]=X[j,i]=1 if i==j else 1/np.sqrt(2);states.append(X)
    Q=np.stack(states);H0=np.einsum('aij,bij->ab',Q,h@Q+Q@h.T);B=np.eye(6)[:,:3]
    rows=[]
    for name,gs,anchor in [('I',[.71,2.07,-2.07],[2.58815e-4,-2.58121e-4]),('II',[.71,2.07,-1.87],[4.58413e-6,4.75919e-6])]:
        V=np.diag([gs[i] if i==j else 0. for i,j in inds]);ev=[]
        for x in [.437,.439]:
            D=B.T@(np.linalg.solve(x*np.eye(6)-H0,B)-np.linalg.solve(x*np.eye(6)-H0-V,B))
            e=np.linalg.eigvalsh((D+D.T)/2);ev.append(float(e[np.argmin(abs(e))]))
        np.testing.assert_allclose(ev,anchor,atol=0,rtol=2e-6)
        rows.append(dict(model=name,energies=[.437,.439],signed_nearest_eigenvalues=ev,min_abs_gap=min(map(abs,ev))))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--port-replay',type=Path,default=ROOT.parent/'s1_s2_ports'/'replay.py',help='Path to s1_s2_ports/replay.py shipped alongside this module.')
    p.add_argument('--out',type=Path,default=ROOT/'outputs');args=p.parse_args()
    spec=importlib.util.spec_from_file_location('q059_four_mode_ports',args.port_replay);f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
    d=dict(port_net_inertia=port_bounds(f),boundary_sign_gaps=endpoint_gaps())
    args.out.mkdir(parents=True,exist_ok=True);(args.out/'sign_stability.json').write_text(json.dumps(d,indent=2)+'\n');print(json.dumps(d,indent=2))
if __name__=='__main__':main()

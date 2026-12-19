#!/usr/bin/env python3
"""Reproduce D08.5 SM S6, Fig. S5: finite coherent packets and synthetic receiver."""
from __future__ import annotations
import argparse
import csv
import json
import sys
import platform
from pathlib import Path
import numpy as np
import scipy

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'upstream'))
import bus_phase as fwd
import packets as rx

def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as fp:
        w=csv.DictWriter(fp,fieldnames=tuple(rows[0]))
        w.writeheader(); w.writerows(rows)

def cstats(matminus,matplus):
    lo,hi=fwd.closure(matminus),fwd.closure(matplus)
    return np.cos(np.angle(hi*lo.conj())),abs(hi/lo),np.sqrt(abs(hi*lo))

def matrix_pivot(M):
    return M[...,1,1]*(M[...,0,0]*M[...,2,2]-M[...,0,2]*M[...,2,0])

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'outputs')
    ap.add_argument('--plot',action='store_true',help='Create an independent data view; not a copy of the typeset artwork.')
    args=ap.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True)
    with np.load(ROOT/'reference'/'dephased_matrices.npz',allow_pickle=False) as a:
        grid=a['offsets'];g1=a['g1'];archived=a['M']; gamma=float(a['gamma'])
        np.testing.assert_allclose(a['h'],fwd.h,rtol=0,atol=1e-15)
        np.testing.assert_allclose(a['w'],fwd.w,rtol=0,atol=1e-15)
        np.testing.assert_allclose([float(a['J']),float(a['E0']),float(a['sigma_E']),float(a['sigma_split']),gamma],[1.5,.34,.003,.004,.0005],atol=1e-15)
    np.testing.assert_array_equal(g1, fwd.g1s)
    integral=fwd.integrate(gamma,kind='deph',ks=g1,nE=16,n=32,sx=.004,nr=32)
    M=fwd.packet(integral,grid,sigma=.003)
    assert M.shape==(481,6,3,3)
    np.testing.assert_allclose(M,archived,rtol=2e-9,atol=4e-12)
    mdiff=float(np.max(abs(M-archived)))
    minpivot=float(np.min(abs(matrix_pivot(M)))); assert minpivot>2e-6
    widx=int(np.argmin(abs(grid-.008))); idx=len(grid)//2
    assert np.isclose(grid[widx],.008) and np.isclose(grid[0],-grid[-1])
    nz,nr,nm=cstats(M[-1-widx],M[widx])
    np.testing.assert_allclose(nz[:4],[-.970,.861,.857,-.741],rtol=0,atol=.00051)
    np.testing.assert_allclose(nr[:4],[.869,.986,.598,4.727],rtol=0,atol=.00051)
    z,r,m=cstats(M[idx::-1],M[idx:]);half=grid[idx:]
    curves=[dict(g1=float(k),s=float(s),z=float(z[i,j]),r=float(r[i,j]),m=float(m[i,j])) for j,k in enumerate(g1) for i,s in enumerate(half)]
    nominal=[dict(g1=float(k),s=.008,z=float(nz[j]),r=float(nr[j]),m=float(nm[j])) for j,k in enumerate(g1)]
    write_csv(out/'S5a_clean_all_spacings.csv',curves);write_csv(out/'nominal_wings.csv',nominal)

    with (ROOT/'reference'/'receiver_rows.csv').open(encoding='utf-8') as fp:
        ref=list(csv.DictReader(fp))
    rows=[];worst_q=0.
    for rr in ref:
        k=float(rr['g1']);gidx=int(np.flatnonzero(np.isclose(g1,k,atol=1e-12,rtol=0))[0])
        sigma=float(rr['noise']);seed=int(rr['seed'])
        a=rx.one_run(M[:,gidx],grid,seed,count=2048,pairs=5,sigma=sigma,mode='cal',center=.001)
        ct=['L','Q','R','rawdet_L','rawdet_Q','rawdet_R']
        for key in ct:
            if a[key]!=int(rr[key]):raise AssertionError((k,sigma,seed,key,a[key],rr[key]))
        qkeys=[f'{v}_{q}' for v in ('cos','m','r','dcos') for q in ('025','500','975')]
        qa=np.array([a[i] for i in qkeys]);qb=np.array([float(rr[i]) for i in qkeys])
        np.testing.assert_allclose(qa,qb,rtol=2e-7,atol=2e-8)
        worst_q=max(worst_q,float(np.max(abs(qa-qb))))
        rows.append(dict(g1=k,epsilon=sigma,seed=seed,scans=2048,crossing_like=a['L'],touch_like=a['Q'],unresolved=a['R'],rawdet_crossing_like=a['rawdet_L'],rawdet_touch_like=a['rawdet_Q'],rawdet_unresolved=a['rawdet_R'],**{key:float(a[key]) for key in qkeys}))
    assert len(rows)==12
    write_csv(out/'S5b_receiver_all.csv',rows)
    mainrows=[q for q in rows if q['epsilon']==3.e-5]
    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,(ax,bx)=plt.subplots(1,2,figsize=(8,3.4),layout='constrained')
        colors=['#bc514c','#33788a','#538997','#ac7268','#775580','#638096']
        for j,k in enumerate(g1):
            lineopts=dict(color=colors[j],ls=['-','--','-.',':','--','-.'][j])
            ax.plot(half,z[:,j],label=f'{k:g}',**lineopts)
            q=mainrows[j];y=q['cos_500'];bx.errorbar(j,y,yerr=[[y-q['cos_025']],[q['cos_975']-y]],fmt='o',color=colors[j],mfc=colors[j] if q['m_500']>.02 else 'white',capsize=3)
        ax.axvspan(.007,.009,color='0.9',zorder=-1);ax.set(xlabel='Half spacing s / Δ',ylabel='Phase cosine z',title='(a) Coherent packets')
        ax.legend(title='g₁ / Δ',fontsize=7,ncol=2)
        bx.set(xticks=range(6),xticklabels=[str(k) for k in g1],xlabel='g₁ / Δ',ylabel='Median z (95% interval)',title='(b) Five-pair scans');bx.tick_params(axis='x',labelrotation=20)
        for axis in (ax,bx):axis.set_ylim(-1.06,1.06)
        fig.savefig(out/'S5_data_check.pdf');plt.close(fig)
    summary=dict(section='D08.5 S6; data for Fig. S5(a,b)',gamma_phi=gamma,shape=list(M.shape),quadrature_total_energy_nodes=len(integral[0]),max_abs_matrix_difference=mdiff,min_abs_ratio_denominator=minpivot,simulated_scans_per_setting=2048,simulated_rows=len(rows),max_abs_receiver_quantile_difference=worst_q,receiver_ordinary_vs_near_dark_note='A finite-band crossing-like call alone does not identify a strict BIC.',versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__))
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2));print('g1      crossing   touch   unresolved  [epsilon=3e-5]')
    for q in mainrows: print(f"{q['g1']:6g}   {q['crossing_like']:4d}   {q['touch_like']:4d}   {q['unresolved']:4d}")
if __name__=='__main__':main()

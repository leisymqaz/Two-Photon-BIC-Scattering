"""Blind finite-precision replay for Q059 D06, Fig. 2 / S4.

Synthesis in main and post-fit scoring are separate from the estimator.
The estimator receives calibrated energy axes, lead J, and the measured complex
reflection and connected kernels; it is not given the candidate dark energy,
the true linear realization, the visible order, or the response/residue matrices.
"""
from pathlib import Path
import argparse
import collections
import json
import time

import numpy as np
from scipy.linalg import svdvals
from scipy.optimize import least_squares

from blind import reflect, shell, realize
from common import geometry, relative
from generate import J, TRUTH, synthesize


HERE = Path(__file__).resolve().parent
CASE_IDS = ("p0", "p5", "p1")
SEED = 759406
# These apply to all model settings; for the noiseless test use the same rule.
GENERIC_RANK_FLOOR = 1e-9
N_MAX = 3  # only the upper size bound for this pilot, not the actual model order
ORDER_FACTOR = 3.0
HOLDOUT_FACTOR = 3.0
E_ACCURACY = 1e-4  # reporting metric only; never used by the estimator


class Rejected(RuntimeError):
    pass


def rv(x):
    return float(np.sqrt(np.mean(np.abs(x)**2)))


def cnorm(rng, shape):
    return (rng.standard_normal(shape) + 1j*rng.standard_normal(shape))/np.sqrt(2)


def measure(rng, clean_r, clean_S, eps):
    # Trial-wide phase offsets: one offset for the one-photon receiver; in
    # S2, one offset per incoming and one per outgoing partition index,
    # fixed across totals. Scans have independently drawn phase offsets.
    rr = clean_r*np.exp(1j*eps*rng.normal()) + eps*cnorm(rng, clean_r.shape)
    a = rng.standard_normal(clean_S.shape[2])
    b = rng.standard_normal(clean_S.shape[1])
    z = clean_S*np.exp(1j*eps*(b[:, None] + a[None, :]))
    block_rms = np.sqrt(np.mean(np.abs(clean_S)**2, axis=(1, 2), keepdims=True))
    z += eps*block_rms*cnorm(rng, clean_S.shape)
    return rr, z


def calibrate(x, r, eps, J):
    """Real rational initializer, then fit the complex raw S1 directly."""
    z, k = x/(2*J), np.arccos(x/(2*J))
    t, s = (np.exp(-1j*k)+r*np.exp(1j*k))/2, 1+r
    # p(z)/q(z)=t/s=m/(2J); avoid dividing by noisy 1+r.
    weight = 1/np.sqrt(np.abs(t)**2 + np.abs(s)**2)
    for n in range(1, N_MAX+1):
        powers = np.polynomial.polynomial.polyvander(z,n-1)
        X = weight[:,None]*np.column_stack((t[:, None]*powers, -s[:, None]*powers))
        y = -weight*t*z**n
        coef, _, rank, _ = np.linalg.lstsq(np.r_[X.real, X.imag], np.r_[y.real, y.imag], rcond=None)
        if rank != 2*n:
            continue
        p = np.polynomial.Polynomial(coef[n:])
        q = np.polynomial.Polynomial(np.r_[coef[:n],1.])
        zr = q.roots()
        if np.max(np.abs(zr.imag)) > 1e-8:
            continue
        zr = np.sort(zr.real)
        residues = (2*J)**2 * p(zr)/q.deriv()(zr)
        if np.min(residues) <= 0:
            continue
        # The algebraic fit only initializes a fit in the raw reflection norm.
        # This prevents large weights from very small cross-multiplied factors.
        def fitted(theta, usejac=False):
            levels, aa=theta[:n],theta[n:]
            dx=x[:,None]-levels[None,:]
            dx=np.where(dx==0,1e-14,dx)
            im=1/dx
            m=im@aa
            outgoing=J*np.exp(1j*k)
            incoming=outgoing.conj()
            den=outgoing-m
            if usejac:
                jac=(outgoing-incoming)[:,None]/den[:,None]**2*np.column_stack((im*im*aa,im))
                return np.r_[jac.real,jac.imag]
            err=(m-incoming)/den-r
            return np.r_[err.real,err.imag]
        theta0=np.r_[2*J*zr,residues]
        if np.any(np.abs(theta0[:n])>=2*J):
            continue
        fit=least_squares(fitted,theta0,jac=lambda T:fitted(T,True),
            bounds=(np.r_[-2*J*np.ones(n),np.zeros(n)],np.r_[2*J*np.ones(n),np.inf*np.ones(n)]),
            ftol=1e-12,xtol=1e-12,gtol=1e-13,max_nfev=200)
        h,w=np.diag(fit.x[:n]),np.sqrt(fit.x[n:])
        if min(np.linalg.eigvalsh(2*J*np.eye(n)+sgn*h-np.outer(w,w)/J)[0] for sgn in (-1,1)) <= 0:
            continue
        if rv(reflect(h,w,x,J)-r) <= max(1e-10,4*eps):
            return h, w
    raise Rejected("linear fit")


def deembed(r, S, eps, J, x, E, split, ne, nx):
    h, w = calibrate(x[:nx], r[:nx], eps, J)
    A, B = geometry(h, w)
    convert = [shell(h,w,E[i],J,split[i],A,B)[0] for i in range(ne)]
    F = np.array([fn(S[i]) for i, fn in enumerate(convert)])
    return F, h,w,A,B


def loewner(E, F):
    x,y = E[::2], E[1::2]
    return np.block([[(F[2*i]-F[2*j+1])/(a-b) for j,b in enumerate(y)] for i,a in enumerate(x)])


def locate(A,B,predict,info,J):
    """Global cumulative count on the same blind grid as S4, plus bisection."""
    free,Q = np.linalg.eigh(A)
    BQ = Q.T@B
    vb = np.array(info["visible_poles_and_ranks"],dtype=float)
    if not vb.size:
        raise Rejected("no poles")
    poles, weights=vb.T
    # Poles this close cannot be separated at the group's fixed
    # dimensionless energy grouping cutoff 1e-5 used in S4.
    def vals(t):
        ar = np.atleast_1d(np.asarray(t, dtype=float))
        P = np.asarray([predict(x) for x in ar])
        F = np.einsum("qi,eq,qj->eij", BQ, 1/(ar[:,None]-free[None,:]), BQ)
        H = P-F
        return np.linalg.eigvalsh((H+H.transpose(0,2,1))/2)
    af=vals([-7*J,-8*J])
    branks=np.sum(np.abs(af)>1e-10,axis=1)
    bases=np.sum(af>1e-10,axis=1)
    if branks[0]!=branks[1] or bases[0]!=bases[1] or not branks[0]:
        raise Rejected("baseline inertia")
    rr,base=int(branks[0]),int(bases[0])
    def count(t):
        ar = np.atleast_1d(np.asarray(t,dtype=float))
        v = vals(ar)
        v = np.take_along_axis(v,np.argsort(np.abs(v),axis=1)[:,-rr:],axis=1)
        return (np.sum(v>0,axis=1)-base + np.sum(free[None,:]<ar[:,None],axis=1)
                 - np.sum(weights[None,:]*(poles[None,:]<ar[:,None]),axis=1)).astype(int)
    gg=np.linspace(-3.97*J,3.97*J,2506)
    yy=count(gg)
    if not np.all(np.diff(yy)>=0) or yy[0]!=0 or yy[-1]!=len(A)-info["visible_order"]:
        raise Rejected("inconsistent global step")
    found=[]
    for q in np.flatnonzero(np.diff(yy)):
        l,u=gg[q:q+2]
        step=int(yy[q+1]-yy[q])
        for _ in range(26):
            m=(l+u)/2
            mid=int(count(m)[0])
            if mid==yy[q]:
                l=m
            elif mid==yy[q+1]:
                u=m
            else:
                raise Rejected("unresolved step")
        e=(l+u)/2
        found.append([float(e),step])
    return found


def estimate(obs1, obs2, eps, abscissae):
    x,E,split,nx,ne,J = abscissae
    r, S = ((a+b)/2 for a,b in zip(obs1,obs2))
    rec = {}
    try:
        F,h,w,A,B=deembed(r,S,eps,J,x,E,split,ne,nx)
        L = loewner(E[:ne],F)
        norm = np.linalg.norm(L,2)
        sval=svdvals(L)/norm
        if eps:
            splits = [deembed(*sweep,eps,J,x,E,split,ne,nx) for sweep in (obs1,obs2)]
            el = np.linalg.norm(loewner(E[:ne],splits[0][0]-splits[1][0]),2)/(2*norm)
        else:
            el=0.
        cut=max(GENERIC_RANK_FLOOR, ORDER_FACTOR*el)
        order=int(np.sum(sval>cut))
        rec.update(s6=float(sval[5]),s7=float(sval[6]),envelope=float(el),cut=float(cut),order=order)
        if not 0<order<=len(A):
            raise Rejected("visible order")
        # Where the putative extra state falls just below the empirical cutoff,
        # do not report a rank. This is an empirical screen, not a bound.
        if sval[order] > 0.8*cut or sval[order-1] < 1.25*cut:
            raise Rejected("ambiguous Loewner rank")
        try:
            predict,info=realize(E[:ne],F,rtol=cut)
        except (AssertionError,ValueError,np.linalg.LinAlgError) as exc:
            raise Rejected("nonphysical poles/residues") from exc
        # Held-out raw amplitudes are NEVER used for calibration, de-embedding
        # training data, choosing the rank, location or computing the cutoff.
        def raw_holdout(pred, model):
            hh,ww,AA,BB=model
            rhat=reflect(hh,ww,x[nx:],J)
            return rhat,np.array([shell(hh,ww,E[i],J,split[i],AA,BB)[1](pred(E[i]))
                                 for i in range(ne,len(E))])
        rr,SS=raw_holdout(predict,(h,w,A,B))
        hr=rv(rr-r[nx:])
        scales=np.linalg.norm(S[ne:],axis=(1,2))
        hs=np.linalg.norm(SS-S[ne:],axis=(1,2))/scales
        rec.update(holdout_r=hr,holdout_S=float(max(hs)))
        if eps:
            hh=[]
            for FF,*model in splits:
                ss=svdvals(loewner(E[:ne],FF))
                if ss[order-1]<=0:
                    raise Rejected("repeat rank")
                c=0.5*(ss[order-1]+ss[order])/ss[0]
                try:
                    rep,_=realize(E[:ne],FF,rtol=c)
                    hh.append(raw_holdout(rep,model))
                except (AssertionError,ValueError,np.linalg.LinAlgError) as exc:
                    raise Rejected("nonphysical repeat") from exc
            u1=rv(hh[0][0]-hh[1][0])/2
            u2=np.linalg.norm(hh[0][1]-hh[1][1],axis=(1,2))/(2*scales)
        else:
            u1,u2=0.,np.zeros(len(hs))
        rband=np.maximum(1e-9,HOLDOUT_FACTOR*(eps+u1))
        Sband=np.maximum(1e-8,HOLDOUT_FACTOR*(eps+u2))
        rec.update(holdout_ratio=max(hr/rband,float(max(hs/Sband))))
        if hr > rband or np.any(hs>Sband):
            raise Rejected("held-out raw amplitudes")
        found=locate(A,B,predict,info,J)
        rec.update(count=int(sum(q[1] for q in found)), dark=found)
        return rec
    except Rejected as exc:
        return dict(rec,rejection=exc.args[0])
    except (FloatingPointError, np.linalg.LinAlgError, AssertionError, ValueError) as exc:
        return dict(rec,rejection=type(exc).__name__)


def summarize(rows, name):
    # Truth is only used downstream of estimate, for scoring.
    truth_count = int(name == "p0")
    truth_e = .34 if truth_count else None
    correct=wrong=fp=0
    er,fp_energies = [],[]
    reject = collections.Counter()
    for row in rows:
        if "rejection" in row:
            reject[row["rejection"]]+=1
        else:
            correct += row["count"]==truth_count
            wrong += row["count"]!=truth_count
            fp += row["count"]>0 and truth_count==0
            if truth_count==1 and row["count"]==1:
                er.append(abs(row["dark"][0][0]-truth_e))
            if truth_count==0 and row["count"]>0:
                fp_energies.extend(u[0] for u in row["dark"])
    def med(key):
        x=[r[key] for r in rows if key in r]
        return float(np.median(x)) if x else None
    return dict(trials=len(rows),right=correct,wrong=wrong,false_positive=fp,
        unresolved=sum(reject.values()),reject_reasons=dict(reject),
        median_position_error=float(np.median(er)) if er else None,
        max_position_error=float(max(er)) if er else None,
        n_energy_within_1e4=int(sum(e<=E_ACCURACY for e in er)),
        median_fp_candidate=float(np.median(fp_energies)) if fp_energies else None,
        median_s6=med("s6"),median_s7=med("s7"),median_envelope=med("envelope"),
        median_cut=med("cut"),median_heldout_r=med("holdout_r"),median_heldout_S=med("holdout_S"),
        visible_orders=dict(collections.Counter(str(r["order"]) for r in rows if "order" in r)))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--errors",nargs="+",type=float,default=[1e-10,1e-8,1e-6])
    ap.add_argument("--trials",type=int,default=24)
    ap.add_argument("--raw-dir",type=Path,default=HERE/"raw")
    ap.add_argument("--output",type=Path,default=HERE/"results.json")
    args=ap.parse_args()
    assert all(e>0 for e in args.errors)
    args.raw_dir.mkdir(exist_ok=True)
    out={"seed":SEED, "rule":dict(max_modes=N_MAX,rank_floor=GENERIC_RANK_FLOOR,order_factor=ORDER_FACTOR,holdout_factor=HOLDOUT_FACTOR),
         "controls":{k:TRUTH[k][2][0] for k in CASE_IDS}, "cells":[]}
    tic=time.monotonic()
    for ci,name in enumerate(CASE_IDS):
        path=args.raw_dir/(name+".npz")
        synthesize(*TRUTH[name], path)
        with np.load(path,allow_pickle=False) as dat:
            x,E,sp,r,S=(dat[k] for k in ["x","E","split","r","S2c"])
            nx,ne,J = (int(dat["x_fit_count"]),int(dat["E_fit_count"]),float(dat["J"]))
        for ei,eps in enumerate([0.]+args.errors):
            rows=[]
            for run in range(args.trials if eps else 1):
                rng=np.random.default_rng(np.random.SeedSequence([SEED,ci,ei,run]))
                abscissae=x,E,sp,nx,ne,J
                if eps:
                    case=estimate(measure(rng,r,S,eps),measure(rng,r,S,eps),eps,abscissae)
                else:
                    case=estimate((r,S),(r,S),eps,abscissae)
                rows.append(case)
            score=summarize(rows,name)
            if eps==0 and score["right"]!=1:
                print("CLEAN BASELINE FAILED",name,rows,flush=True)
                raise RuntimeError("clean control changed")
            out["cells"].append(dict(case=name,g=TRUTH[name][2][0],eps=eps,summary=score,trials=rows))
            args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
            print(name,eps,json.dumps(score),"%7.2f s"%(time.monotonic()-tic),flush=True)


if __name__=="__main__":
    main()


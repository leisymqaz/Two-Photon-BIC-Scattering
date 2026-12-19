#!/usr/bin/env python3
"""Exact checks of the 3-mode monochromatic model at e=17/50 (SI S6)."""
import sys,json,argparse
from pathlib import Path
import sympy as sp

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'outputs');out=ap.parse_args().out;out.mkdir(exist_ok=True,parents=True)
 h=sp.Matrix([[669,300,0],[300,-131,0],[0,0,469]])/700;w=sp.Matrix([1,1,2])/4;e=sp.Rational(17,50);X=sp.Matrix([[-6,4,1],[4,2,-3],[1,-3,1]])
 x,E=sp.symbols('x E');a=(x*sp.eye(3)-h).adjugate()*w;D=[]
 for f in a:
  alpha,beta,chi=sp.Poly(f,x).all_coeffs()
  D.append((chi**2+beta*chi*E+alpha*chi*E**2,beta**2-2*alpha*chi+alpha*beta*E,alpha**2))
 D=sp.Matrix(D); pol=sp.factor(D.det());assert sp.simplify(pol+3*(50*E-17)*(350*E-619)*(350*E+31)/38416000000)==0
 z=sp.Matrix([6,-2,-1]);assert D.subs(E,e).T*z==sp.zeros(3,1)
 assert X*w==sp.zeros(3,1) and e*X-h*X-X*h.T==sp.diag(*z) and sp.trace(X.T*X)==93
 inds=((0,0),(0,1),(0,2),(1,1),(1,2),(2,2));ranks=[]
 for g1 in map(sp.Rational,['-1','-4/5','-6/5','-49/50','-1001/1000','-999/1000']):
  g=[g1,-1,-1];columns=[];touch=[]
  for i,j in inds:
   T=sp.zeros(3,3);T[i,j]=T[j,i]=1
   Y=e*T-h*T-T*h.T-sp.diag(*(g[k]*T[k,k] for k in range(3)))
   columns.append(sp.Matrix([Y[u,v] for u,v in inds]));touch.append(T*w)
  A,R=sp.Matrix.hstack(*columns),sp.Matrix.hstack(*touch)
  d=6-A.col_join(R).rank();assert d==(1 if g1==-1 else 0)
  ranks.append(dict(g1=str(g1),central_eigenspace_dimension=6-A.rank(),strict_dark_dimension=d))
 result=dict(energy=str(e),external_det=str(pol),common_source_null_vector=[6,-2,-1],dark_derivative_norm=93,networks=ranks,meaning='Exact dark dimension of the ideal lossless model; not inferred from the finite-packet calls.')
 (out/'monochromatic_exact.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,indent=2))
if __name__=='__main__': main()

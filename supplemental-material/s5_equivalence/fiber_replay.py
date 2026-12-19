#!/usr/bin/env python3
"""D03 exact finite-fiber certificate. Python 3 + SymPy, no manuscript input."""
import sympy as S
from itertools import combinations_with_replacement, product
r, q, I, Z = S.sqrt, S.Rational, S.I, S.zeros
def simple(M): return M.applyfunc(S.simplify)
h=S.Matrix([[q(-1,2),q(3,2),1,0],[q(3,2),-3,0,0],[1,0,3,q(3,2)],[0,0,q(3,2),q(7,2)]])
w=S.Matrix([1,0,1,0])/2
assert S.Matrix.hstack(*[h**k*w for k in range(4)]).det()==q(12375,256)
pairs=list(combinations_with_replacement(range(4),2))
E=S.eye(4)
B=[]
for i,j in pairs:
    v=E[:,i]*E[:,j].T
    B.append(v if i==j else (v+v.T)/r(2))
def vec(X): return S.Matrix([(b.H*X).trace() for b in B])
R=S.Matrix.hstack(*[b*w for b in B])
A=S.Matrix.hstack(*[vec(h*b+b*h.T) for b in B])
t=q(3,2); T=r(2)*t; lams=[1,-1]; m0=q(31,4)
def core(m1,m2):
    V=Z(10)
    for (a,ld,m) in [(0,1,m1),(2,-1,m2)]:
        idx=[pairs.index(D) for D in [(a,a),(a,a+1),(a+1,a+1)]]
        block=S.Matrix([[ld,0,ld],[0,2*ld,-2*T],[ld,-2*T,ld*(m-3)]])
        for i,ii in enumerate(idx):
            for j,jj in enumerate(idx): V[ii,jj]=block[i,j]
    return A+V
L=core(m0,m0); M=simple(R*(L-A)*R.H); N=simple(R*(L**2-A**2)*R.H-h*M-M*h)
assert M==S.diag(q(1,4),q(1,4),q(-1,4),q(-1,4))
assert N==S.diag(q(3,4),q(3,4),q(-3,2),q(-3,2))
print('First excess moment M =',M.diagonal())
print('Centered second excess moment N =',N.diagonal())
# Check generic local Kerr matrix directly without square roots of angles.
# Write a=tan(theta)>0, then cos=1/sqrt(1+a^2), sin=a/sqrt(1+a^2).
a=S.symbols('a', positive=True); z=S.symbols('z',nonzero=True); ld=S.symbols('lambda',real=True)
def formal_star(expr): return expr.subs(z,1/z)
norm=1+a*a
p1=S.Matrix([1,r(2)*a/z,(a/z)**2])/norm
p2=S.Matrix([(a*z)**2,-r(2)*a*z,1])/norm
g1,g2=ld*norm,ld*norm/a**2
V=g1*p1*p1.applyfunc(formal_star).T+g2*p2*p2.applyfunc(formal_star).T
x=1/norm; y=a*a/norm; p=x*y; ss=a/norm
K=r(2)*ld*(y-x)/ss
generic=S.Matrix([[ld,0,ld*z**2],[0,2*ld,K*z],[ld/z**2,K/z,ld*(1/p-3)]])
assert simple(V-generic)==Z(3)
# Difference of the two entries of four times N/lambda, onsite eigenbasis.
C=(z+1/z)/2
gap=(g1-g2)+2*t*(a+1/a)*C
assert S.factor(gap-(ld*(y-x)+2*t*ss*C)/p)==0
assert S.simplify(T*(1+z*z)+K*z-z*r(2)/ss*(ld*(y-x)+2*t*ss*C))==0
print('Unit-circle tensor factorization and second-moment condition: exact')
# When N is block-scalar the above quotient vanishes. Rephase dd by z^2.
# All canonical coefficients are now fixed, except its diagonal contributions.
# Third moment, independently as direct symbolic expansion on the full ten-state pair core.
m1,m2=S.symbols('m1 m2',real=True)
C0=core(m1,m2); D=C0-L
assert R*D==Z(4,10)
dark=[S.eye(10)[:,pairs.index((i,i))] for i in (1,3)]
qv=[simple(R*L*v) for v in dark]
assert qv==[(E[:,0]-t*E[:,1])/2,(-E[:,2]-t*E[:,3])/2]
pred=(m1-m0)*qv[0]*qv[0].T-(m2-m0)*qv[1]*qv[1].T
assert simple(R*(C0**3-L**3)*R.H-pred)==Z(4)
assert qv[0].dot(qv[1])==0 and qv[0].dot(qv[0])==q(13,16) and qv[1].dot(qv[1])==q(13,16)
print('q1, q2 =',qv[0].T,qv[1].T)
print('Two independent squared norms = 13/16; hence m1=m2=31/4.')
# Verify the continuum roots collapse to the four D03 networks and compare spectra.
xx=(1-r(q(15,31)))/2; yy=1-xx
assert S.simplify(xx*yy-q(4,31))==0
dark_seed=S.Matrix([[-2,-3,2,-3],[-3,4,3,1],[2,3,-2,3],[-3,1,3,4]])
v0=vec(dark_seed);assert simple((L-S.eye(10)/2)*v0)==Z(10,1) and R*v0==Z(4,1)
assert S.Matrix.vstack(*[R*L**k for k in range(10)]).rank()==9
v=S.symbols('v')
occs={}
for signs in product((1,-1),repeat=2):
    U=S.eye(10);Vtrue=Z(10);X=dark_seed.copy()
    for i,ld0,sgn in zip((0,2),lams,signs):
        zz=(-ld0*r(15)+I*sgn*r(21))/6
        assert S.simplify(zz*S.conjugate(zz)-1)==0
        kk=ld0*r(30)/2
        vv=generic.subs({ld:ld0,z:zz,a:r(yy)/r(xx)})
        vv=simple(vv)
        idx=[pairs.index(P) for P in ((i,i),(i,i+1),(i+1,i+1))]
        for j,u in enumerate(idx):
            for k,s in enumerate(idx): Vtrue[u,s]=vv[j,k]
        U[idx[2],idx[2]]=S.simplify(zz**2)
        X[i+1,i+1]*=S.simplify(S.conjugate(zz)**2)
    assert simple(R*U-R)==Z(4,10)
    assert simple(U*(A+Vtrue)*U.H-L)==Z(10)
    G=simple(X*X.H);rho=simple(G/G.trace());poly=S.factor(rho.charpoly(v).as_expr())
    rank=4-(min(k[0][0] for k in S.Poly(poly,v).terms()))
    assert rank==(2 if signs[0]==signs[1] else 3)
    occs[signs]=poly
    print('signs', signs, 'rank',rank,'natural occupation characteristic polynomial:',poly)
assert occs[(1,1)]==occs[(-1,-1)] and occs[(1,-1)]==occs[(-1,1)]
print('PASS. Exactly four ordered-by-contact site-axis realizations; exactly two occupation spectra.')

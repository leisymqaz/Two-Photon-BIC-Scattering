"""Exact independent check of the entries quoted for Fig. 3 in D08.5 SI S5.

A pair (a,b) represents a + i*sqrt(35)*b. Matrix entries of 3 X are
integers in this representation, so no thresholds or algebra packages are used.
"""
from fractions import Fraction as F
from itertools import combinations, permutations

def mul(p,q):
    a,b=p;c,d=q
    return a*c-35*b*d,a*d+b*c

def det(m):
    n=len(m)
    a=b=0
    for perm in permutations(range(n)):
        s=(-1)**sum(x>y for i,x in enumerate(perm) for y in perm[i+1:])
        p=(s,0)
        for i,j in enumerate(perm): p=mul(p,m[i][j])
        a+=p[0];b+=p[1]
    return a,b

def minor(x, rows, cols):
    return det([[x[i][j] for j in cols] for i in rows])

def check(ok):
    if not ok: raise ArithmeticError('S5 exact entry mismatch')

def run():
    base=[[-2,-3,2,-3],[-3,4,3,1],[2,3,-2,3],[-3,1,3,4]]
    for signs in [(1,1),(-1,1),(-1,-1),(1,-1)]:
        x=[[(3*xij,0) for xij in row] for row in base]
        for i,lam,eta in zip([1,3],[1,-1],signs): x[i][i]=(-2,2*lam*eta)
        # All upper and lower matrix entries enter Tr(X X^dagger).
        def gram(i,j):
            terms=[mul(x[i][k],(x[j][k][0],-x[j][k][1])) for k in range(4)]
            return tuple(map(sum,zip(*terms)))
        g=[[gram(i,j) for j in range(4)] for i in range(4)]
        tr=sum(g[i][i][0] for i in range(4));check(tr==9*122)
        purity=F(sum(a*a+35*b*b for row in g for a,b in row),tr**2)
        rank=next(k for k in range(4,0,-1) if any(
            minor(x,i,j)!=(0,0) for i in combinations(range(4),k) for j in combinations(range(4),k)))
        check(rank==(2 if signs[0]==signs[1] else 3))
        check(purity==(F(3961,7442) if rank==2 else F(35089,66978)))
        if signs==(1,1):
            check(minor(x,(0,1),(0,1))==(-69,-12))
        if signs==(-1,1):
            check(minor(x,(0,1,3),(0,1,3))==(1680,276))
        print(f'{signs}: rank={rank}, Tr(XX*)={tr//9}, purity={purity}')
    # Two off-diagonal pairs in a single onsite interaction block change
    # under eta_1 -> -eta_1; the second block does not.
    csq,ssq=F(15,36),F(21,36)
    dist2=2*(16*csq*ssq + F(30,4)*4*ssq)
    check(dist2==F(385,9))
    print('Squared Frobenius distance V(++), V(-+):',dist2)
    print('SI S5 principal minors of 3X: -69-12i sqrt(35); 1680+276i sqrt(35).')
    print('PASS')
if __name__=='__main__':
    run()

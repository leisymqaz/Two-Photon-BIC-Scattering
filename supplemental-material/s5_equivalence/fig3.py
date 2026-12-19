"""Regenerate Q059 D08 Figure 3 from Sec. S5.

Usage: python fig3.py [--output PATH] [--audit PATH]
Energy is in units of Delta. Code variable H is the one-photon h.\nThe audit field one_sided_j stores the left and right counts I_B.  The plotted data use the actual two-photon
Hamiltonians, not the reference proposal graphic or a fit to its bars.
"""
from argparse import ArgumentParser
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement
from pathlib import Path
import json
import numpy as np

H = np.array([[-.5, 1.5, 1., 0.], [1.5, -3., 0., 0.],
              [1., 0., 3., 1.5], [0., 0., 1.5, 3.5]])
W = np.array([.5, 0., .5, 0.])
J = 4.
XSTAR = np.array([[-2, -3, 2, -3], [-3, 4, 3, 1],
                  [2, 3, -2, 3], [-3, 1, 3, 4]], complex)
SIGNS = ((1, 1), (-1, 1), (-1, -1), (1, -1))
PAIR = list(combinations_with_replacement(range(4), 2))

def coeff(x):
    return np.array([x[i, j] * (1 if i == j else np.sqrt(2)) for i,j in PAIR])

def from_coeff(v):
    x = np.zeros((4, 4), complex)
    for (i, j), a in zip(PAIR, v):
        x[i,j] = x[j,i] = a / (1 if i == j else np.sqrt(2))
    return x

def shared_pair_data():
    basis = [from_coeff(v) for v in np.eye(10)]
    a = np.column_stack([coeff(H@x+x@H.T) for x in basis])
    contact = np.column_stack([x@W for x in basis])
    assert np.all(np.linalg.svd(contact,compute_uv=False)>1e-2)
    plus, minus = np.array([1.,0.,1.,0.])/np.sqrt(2), np.array([1.,0.,-1.,0.])/np.sqrt(2)
    b = np.column_stack([coeff(np.outer(plus,plus))]+[
        coeff((np.outer(plus,u)+np.outer(u,plus))/np.sqrt(2))
        for u in [minus,np.eye(4)[1],np.eye(4)[3]]])
    assert np.linalg.norm((np.eye(10)-b@b.conjugate().T)@contact.conjugate().T)<1e-14
    assert np.linalg.norm(b.conj().T@b-np.eye(4)) < 1e-12
    return a, contact, b

def exact_pair_rank(signs):
    # 3 X_eta lives in Q[i sqrt(35)]. Its (d_i,d_i) entries are -2 + 2 lambda_i eta_i i sqrt(35).
    from itertools import permutations
    x3 = [[(int(3*v.real), 0) for v in row] for row in XSTAR]
    for i, lam, eta in zip((1, 3), (1, -1), signs):
        x3[i][i]=(-2, 2*lam*eta)
    def mul(p,q): return (p[0]*q[0]-35*p[1]*q[1],p[0]*q[1]+p[1]*q[0])
    def det(m):
        a=b=0
        for p in permutations(range(len(m))):
            fac=(1,0)
            for i,j in enumerate(p): fac=mul(fac,m[i][j])
            si=(-1)**sum(p[i]>p[j] for i in range(len(p)) for j in range(i+1,len(p)))
            a+=si*fac[0];b+=si*fac[1]
        return a,b
    for n in range(4,0,-1):
        for rows in combinations(range(4),n):
            for cols in combinations(range(4),n):
                if det([[x3[i][j] for j in cols] for i in rows]) != (0,0):
                    return n
    return 0

def verify():
    a, r, b = shared_pair_data()
    a_e = np.linalg.eigvalsh(a)
    assert not np.any((a_e >= .49) & (a_e <= .51))
    one = np.linalg.det(np.column_stack([np.linalg.matrix_power(H,k)@W for k in range(4)]))
    np.testing.assert_allclose(one,12375/256,atol=2e-12,rtol=0)
    c = np.sqrt((1-np.sqrt(15/31))/2)
    s = np.sqrt(1-c*c)
    branches=[]; all_l=[]; all_shared=[]; unitary_diffs=[]; boundary_diff=[]
    for j, eta in enumerate(SIGNS):
        l=a.copy()
        z = tuple((-lam*np.sqrt(15)+1j*si*np.sqrt(21))/6
                  for lam,si in zip((1,-1),eta))
        t=np.eye(10,dtype=complex)
        phases=[]
        for k, (lam, zi) in enumerate(zip((1,-1),z)):
            ind=(2*k,2*k+1)
            ei,ej=np.eye(4)[:,ind].T
            u=c*ei+zi.conjugate()*s*ej
            v=-zi*s*ei+c*ej
            assert np.isclose(np.vdot(u,u),1) and np.isclose(np.vdot(v,v),1) and abs(np.vdot(u,v))<1e-14
            for q,g in [(u,lam/c**2),(v,lam/s**2)]:
                q2=coeff(np.outer(q,q))
                l+=g*np.outer(q2,q2.conjugate())
            product=np.vdot(u,W).conjugate()*np.vdot(u,H@v)*np.vdot(v,W)
            np.testing.assert_allclose(product, ((5,11)[k]+1j*eta[k]*np.sqrt(651))/248,atol=5e-15,rtol=0)
            phases.append(float(np.angle(product)))
            ii=PAIR.index((ind[1],ind[1]))
            t[ii,ii]=zi**2
        shared=t@l@t.conjugate().T
        bound_err=float(np.max(np.abs(r@t-r)))
        boundary_diff.append(bound_err);assert bound_err<1e-15
        lx=np.linalg.eigvalsh(l)
        candidates=lx[(lx >= .49) & (lx <= .51)]
        assert candidates.size==1 and abs(candidates[0]-.5)<3e-14
        x=from_coeff(t.conjugate().T@coeff(XSTAR))
        trace=np.trace(x@x.conjugate().T).real
        np.testing.assert_allclose(trace,122.,atol=3e-14,rtol=0)
        np.testing.assert_allclose(l@coeff(x),.5*coeff(x),atol=3e-14,rtol=0)
        np.testing.assert_allclose(x@W,np.zeros(4),atol=1e-14,rtol=0)
        # Any compact dark eigenvector annihilates all R L_*^k. This rank
        # check uses a scaled L_* to avoid overflow/poor conditioning.
        Ls=shared/np.linalg.norm(shared,2)
        stacked=np.vstack([r@np.linalg.matrix_power(Ls,k) for k in range(10)])
        singulars=np.linalg.svd(stacked,compute_uv=False)
        assert singulars[-2]>1e-3 and singulars[-1]<1e-14
        eig=np.linalg.eigvalsh(x@x.conjugate().T/trace)[::-1]
        rank=exact_pair_rank(eta)
        assert rank==2+j%2
        assert np.all(eig[:rank]>.1) and np.all(np.abs(eig[rank:])<3e-15)
        eig[rank:]=0.
        np.testing.assert_allclose(eig.sum(),1.,atol=1e-15,rtol=0)
        purity=(F(3961,7442),F(35089,66978))[j%2]
        assert abs(np.dot(eig,eig)-float(purity))<1e-15
        branches.append(dict(signs=eta, phases_rad=phases, dark_energy=.5, multiplicity=1,
                             trace=float(trace), occupations=eig.tolist(), rank=rank,
                             normalized_purity=float(purity), one_sided_j=[]))
        all_l.append(l);all_shared.append(shared)
    assert [f"{c['occupations'][2]:.4f}" for c in branches]==["0.0000","0.1503","0.0000","0.1503"]
    for xx in all_l:
        def boundary(z,m):return b.conj().T@np.linalg.solve(z*np.eye(10)-m,b)
        for e in (.49,.51):
            g=boundary(e,a)-boundary(e,xx)
            vals=np.linalg.eigvalsh((g+g.conjugate().T)/2)
            assert min(abs(vals))>1e-6
            branch=branches[len(unitary_diffs)]
            branch['one_sided_j'].append(int(np.count_nonzero(vals<0)))
        assert branch['one_sided_j']==[1,2]
        err=max(float(np.max(np.abs(boundary(e,all_l[0])-boundary(e,xx)))) for e in [-4.25,-1.17,.49,.51,2.83,6.7])
        unitary_diffs.append(err)
    for lo in all_shared[1:]:
        np.testing.assert_allclose(all_shared[0],lo,atol=5e-15,rtol=0)
    assert max(unitary_diffs)<1e-10
    residues = []
    e0,Q = np.linalg.eigh(all_shared[0])
    assert np.min(np.diff(e0))>0.25
    assert np.all(np.abs(e0)<4*J)
    for i, e in enumerate(e0):
        v = b.conjugate().T @ Q[:,i]
        P = np.outer(v,v.conjugate())
        if abs(e-.5)<1e-12:
            assert np.linalg.norm(P)<1e-28
            residues.append(dict(energy=.5,visible_rank=0,tile=P.real.tolist()))
        else:
            assert np.trace(P).real>1e-2 and np.linalg.matrix_rank(P,tol=1e-12)==1
            residues.append(dict(energy=float(e),visible_rank=1,tile=P.real.tolist()))
        assert np.max(np.abs(P.imag)) < 1e-14
        for ll in all_l:
            E,Z=np.linalg.eigh(ll)
            np.testing.assert_allclose(E,e0,atol=3e-14,rtol=0)
            v2=b.conjugate().T@Z[:,i]
            np.testing.assert_allclose(np.outer(v2,v2.conjugate()),P,atol=3e-14,rtol=0)
    mat = np.asarray([z['tile'] for z in residues])
    np.testing.assert_allclose(mat.sum(axis=0),np.eye(4),atol=3e-14,rtol=0)
    assert [k['visible_rank'] for k in residues]==[1,1,1,0,1,1,1,1,1,1]
    assert -0.5 < mat.min() < 0 < mat.max() < .5
    return dict(residues=residues,residue_matrix_range=[float(mat.min()),float(mat.max())],
                residue_color_limits=[-.5,.5],residue_units='dimensionless',
                residue_frame=['b+b+','b+b-','b+d1','b+d2'],pair_band=[-4*J,4*J],branches=branches, common_linear_hamiltonian=H.tolist(), common_contact=W.tolist(),
                lead_hopping=J, dark_region=[.49,.51], free_multiplicity=0, visible_residue_rank=0,
                exact_pair_ranks=[e['rank'] for e in branches],
                common_dark_unitary_error=float(np.max(np.abs(all_shared[0]-all_shared[1]))),
                contact_preservation_errors=boundary_diff,
                compressed_resolvent_max_difference=max(unitary_diffs),
                scattering_identification='S1: common h,w,J; S2,c: contact-preserving pair conjugations and common linear reference, as proved in S5.',
                source='Sec. S5, exact two-pair model and mode rotation; Fig. 3 graphical proposal used only for layout')

def plot(d, output):
    import matplotlib as mpl
    mpl.use('Agg')
    from matplotlib import pyplot as plt, font_manager
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
    sans = 'Arial' if any(x.name=='Arial' for x in font_manager.fontManager.ttflist) else 'Liberation Sans'
    mpl.rcParams.update({
        'font.family':sans,'font.size':7.5,'pdf.fonttype':42,'ps.fonttype':42,
        'mathtext.fontset':'custom','mathtext.rm':sans,'mathtext.it':sans+':italic',
        'mathtext.bf':sans+':bold','mathtext.fallback':'stixsans',
        'axes.linewidth':.57,'xtick.major.pad':1.8,'ytick.major.pad':1.8})
    width,height=243.77953,198.
    f=plt.figure(figsize=(width/72,height/72),facecolor='white')
    ink='#172E41';muted='#405B6A';frame='#899CA7'
    edge=['#087E9B','#C65049'];fill=['#63ADBF','#EA827A'];light=['#E7F4F7','#FCF0EE']
    a=f.add_axes([0,0,1,1]);a.set(xlim=(0,width),ylim=(0,height));a.axis('off')
    def txt(x,y,s,**kw):
        opts={'ha':'center','va':'center','fontsize':7.35,'color':ink}
        opts.update(kw)
        return a.text(x,y,s,**opts)
    def panel(y,tag):
        txt(4.2,y,'('+tag+')',ha='left',weight='bold',fontsize=9.)
    def ln(p,q,col,w=.55):
        a.plot(*zip(p,q),color=col,lw=w,solid_capstyle='round',zorder=1)
    panel(190.5,'a');panel(123.9,'b');panel(67.5,'c')
    sym=['(+, +)','(−, +)']
    for k,(cx,br) in enumerate(zip([65.,181.],d['branches'][:2])):
        col=edge[k]
        txt(cx,190.5,sym[k],fontsize=8.4,weight='bold',color=col)
        u1,v1,u2,v2=(cx-23.3,177.2),(cx-28.0,153.5),(cx+22.0,177.2),(cx+29.7,153.5)
        contact=(cx,140.0)
        for u,v,shade in [(u1,v1,light[k]),(u2,v2,'#F0F5F7')]:
            a.add_patch(Polygon([u,v,contact],fc=shade,ec='none',closed=True,zorder=0))
        for left in [u1,v1]:
            for right in [u2,v2]:ln(left,right,frame,.52)
        for u,v,col2,ph,tx,align in [
            (u1,v1,col,br['phases_rad'][0],v1[0]-2.2,'right'),
            (u2,v2,muted,br['phases_rad'][1],v2[0]+2.2,'left')]:
            ln(contact,v,col2,.85);ln(u,contact,col2,.85);ln(v,u,col2,1.04)
            q0=tuple(np.asarray(v)+.27*(np.asarray(u)-v))
            q1=tuple(np.asarray(v)+.66*(np.asarray(u)-v))
            a.add_patch(FancyArrowPatch(q0,q1,arrowstyle='-|>',lw=.78,
                       mutation_scale=7.2,color=col2,shrinkA=0,shrinkB=0,zorder=2))
            for point in [u,v]:a.plot(*point,'o',color=col2,mfc='white',mew=.83,ms=4.6,zorder=3)
            txt(tx,165.4,f'{ph:+.2f}'.replace('-','−'),ha=align,color=col2)
        ln(contact,(cx+27.,140.),muted,.69)
        for dx,ms in [(0,4.0),(8.,2.6),(16.,2.6),(24.,2.6)]:
            a.plot(cx+dx,140.,'o',mec=muted,mfc=muted if dx==0 else '#93B5C1',mew=.48,ms=ms)
        txt(cx+32.,140.5,'…',color=muted)

    # Signed element colors use the same sea-blue / coral hue as A and C.
    cmap=LinearSegmentedColormap.from_list('sea-coral',['#3F91A8','#FBFDFD','#DE766E'],N=257)
    colors=lambda u:cmap(np.clip(u+.5,0,1))
    cl,cr,cy=167.,221.,122.1
    for i in range(108):
        x=cl+(cr-cl)*i/108
        fc=colors((i+.5)/108-.5)
        a.add_patch(Rectangle((x,cy),min((cr-cl)/108+.16,cr-x),3.4,fc=fc,ec='none',lw=0))
    a.add_patch(Rectangle((cl,cy),cr-cl,3.4,fc='none',ec='#B7C9D1',lw=.32))
    txt(cl-2.6,123.8,'−0.5',ha='right')
    txt(cr+2.6,123.8,'+0.5',ha='left')
    start,step,side,bottom=30.4,21.1,18.0,95.2
    for k,it in enumerate(d['residues']):
        cx=start+k*step;xl=cx-side/2
        if it['visible_rank']:
            for j,row in enumerate(it['tile']):
                for i,val in enumerate(row):
                    a.add_patch(Rectangle((xl+i*side/4,bottom+(3-j)*side/4),side/4,side/4,
                                 fc=colors(val),ec='white',lw=.13))
            a.add_patch(Rectangle((xl,bottom),side,side,fc='none',ec=frame,lw=.48))
        else:
            a.add_patch(Rectangle((xl,bottom),side,side,fc='#FAFCFD',ec=ink,lw=.69,ls=(0,(2,1.45))))
            txt(cx,bottom+side/2,'0',fontsize=9.1)
            txt(cx,bottom-14.0,'BIC',weight='bold',fontsize=7.45)
        txt(cx,bottom-5.9,f"{it['energy']:.2f}".replace('-','−'),fontsize=6.8,
            weight='bold' if not it['visible_rank'] else 'normal')
    txt(4.2,bottom-5.9,r'$E/\Delta$',ha='left',fontsize=7.45)

    # Panels are independently indexed, with equal widths and a common y scale.
    # The sign choices in each color are conjugate partners with the same spectrum.
    group=[(d['branches'][0], '(+, +)  (−, −)'),(d['branches'][1], '(−, +)  (+, −)')]
    for i, (br,label) in enumerate(group):
        px=24.0+i*115.75;py,pw,ph=18.6,97.,39.1
        txt(px+pw/2,67.5,label+'   Rank '+str(br['rank']),color=edge[i],weight='bold',fontsize=7.3)
        b=f.add_axes([px/width,py/height,pw/width,ph/height])
        b.set(xlim=(.48,4.52),ylim=(0,.77),xticks=[1,2,3,4],
              yticks=[0,.35,.70],yticklabels=['0','0.35','0.70'])
        b.spines['top'].set_visible(False);b.spines['right'].set_visible(False)
        for sp in b.spines.values():sp.set_color(ink)
        b.tick_params(direction='in',length=2.25,width=.55,color=ink,labelcolor=ink,labelsize=7.35)
        if i:b.tick_params(labelleft=False)
        occ=br['occupations']
        b.bar(np.arange(1,5),occ,width=.54,color=fill[i],edgecolor=edge[i],lw=.50,zorder=2)
        for j,v in enumerate(occ):
            if not v:b.hlines(0,j+1-.27,j+1+.27,color=edge[i],lw=1.04,clip_on=False,zorder=3)
        x=3;v=occ[x-1]
        b.text(x,v+.052,'0' if i==0 else f'{v:.4f}',ha='center',va='bottom',
               fontsize=7.35,color=edge[i],weight='bold',zorder=4)
    txt(130.4,5.5,'Orbital index',fontsize=7.8)
    # No title belongs to the graphic. The caption and panel descriptions are in main.tex.
    f.savefig(output,metadata={'Title':'','Subject':'','Creator':'Q059 figure source'})
    plt.close(f)


def main():
    p=ArgumentParser()
    p.add_argument('--output',type=Path,default=Path(__file__).parent/'assets_root'/'Fig3.pdf')
    p.add_argument('--audit',type=Path)
    args=p.parse_args()
    checks=verify()
    if args.audit:args.audit.write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    plot(checks,args.output)
    for item in checks['branches']:
        print(item['signs'],item['occupations'],'rank',item['rank'],'I_B',item['one_sided_j'])

if __name__ == '__main__':
    main()

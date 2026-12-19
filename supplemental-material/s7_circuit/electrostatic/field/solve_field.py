"""Independent divergence-form electrostatic field solver; no proprietary solver/results.

Units: geometry um; C fF. Example:
  OPENBLAS_NUM_THREADS=1 python solve_field.py --max-level 2 --output run
Requires only Python >=3.10, NumPy, SciPy. Runs on Linux/macOS/Windows.
All conductors/metal surfaces and box boundaries lie EXACTLY on mesh coordinates.
Free nodes use a 7-point vertex-centered conservative finite-volume stencil. A
symmetric V-cycle preconditions PCG. Independent charge and E-field-energy
evaluations and a 1D parallel-plate analytic test audit the normalization.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import scipy
from scipy import sparse as sp
from scipy.sparse import linalg as sla
EPS0 = 8.8541878188e-12
UM_TO_FF = EPS0*1e-6*1e15
HERE=Path(__file__).resolve().parent

def dual_width(v):
    h=np.diff(v)
    return .5*np.r_[h[0],h[:-1]+h[1:],h[-1]]

def grids(geom,step,shape):
    axes=[]
    for d in range(3):
        edges=sorted({float(v[k][d]) for v in [geom["background"]]+geom["electrodes"] for k in ("min","max")})
        p=[edges[0]]
        for lo,hi in zip(edges,edges[1:]):
            n=max(2,int(np.ceil((hi-lo)/step-1e-12))); s=np.arange(1,n+1)/n
            vals=lo+(hi-lo)*(s-shape*np.sin(2*np.pi*s)/(2*np.pi))
            vals[-1]=hi; p.extend(vals)
        axes.append(np.array(p))
    return axes

def edge_transform(axes,geom,power):
    if power==1: return axes
    # Smooth symmetric coordinate transform on each consecutive pair of
    # conductor-edge planes. Refine in logical coordinates, not by remeshing.
    out=[]
    for d,a in enumerate(axes):
        t=a.copy()
        faces=sorted({float(v[k][d]) for v in [geom["background"]]+geom["electrodes"] for k in ("min","max")})
        for lo,hi in zip(faces,faces[1:]):
            mask=(a>lo)&(a<hi);u=(a[mask]-lo)/(hi-lo)
            left=u**power;right=(1-u)**power;t[mask]=lo+(hi-lo)*left/(left+right)
        out.append(t)
    return out

def refine(axis):
    # Every coarse vertex is retained exactly.
    r=np.empty(2*len(axis)-1);r[::2]=axis;r[1::2]=(axis[:-1]+axis[1:])/2;return r

def labels(axes,geom):
    ns=tuple(map(len,axes)); lab=np.full(ns,-2,dtype=np.int8)
    lab[[0,-1],:,:]=-1;lab[:,[0,-1],:]=-1;lab[:,:,[0,-1]]=-1
    for i,b in enumerate(geom["electrodes"]):
        ix=[np.flatnonzero((a>=lo-1e-12)&(a<=hi+1e-12)) for a,lo,hi in zip(axes,b["min"],b["max"])]
        lab[np.ix_(*ix)]=i
    return lab

def stencil(axes):
    x,y,z=axes;n=(len(x),len(y),len(z));nx,ny,nz=n
    wx,wy,wz=list(map(dual_width,axes)); gx=wy[None,:,None]*wz[None,None,:]/np.diff(x)[:,None,None]
    gy=wx[:,None,None]*wz[None,None,:]/np.diff(y)[None,:,None]
    gz=wx[:,None,None]*wy[None,:,None]/np.diff(z)[None,None,:]
    diag=np.zeros(n)
    diag[:-1]+=gx;diag[1:]+=gx;diag[:,:-1]+=gy;diag[:,1:]+=gy;diag[:,:,:-1]+=gz;diag[:,:,1:]+=gz
    yy=np.zeros(n); yy[:,:-1]=-gy;zz=np.zeros(n);zz[:,:,:-1]=-gz
    a,b,c=-gx.ravel(),yy.ravel()[:-nz],zz.ravel()[:-1]
    K=sp.diags((a,b,c,diag.ravel(),c,b,a),(-ny*nz,-nz,-1,0,1,nz,ny*nz),format="csr")
    K.eliminate_zeros()
    return K

def prolong(q,fine):
    n=len(q); new=2*n-1
    a=np.arange(n); b=np.arange(n-1)
    w=(fine[1::2]-q[:-1])/np.diff(q)
    return sp.csr_matrix((np.r_[np.ones(n),1-w,w],(np.r_[2*a,2*b+1,2*b+1],np.r_[a,b,b+1])),shape=(new,n))

def reader(nested):
    n=len(nested)
    def cycle(level, r):
        (A,dinv,P,Pt,lu)=nested[level]
        if level==0:return lu.solve(r)
        x=.74*(dinv*r);x+=.74*dinv*(r-A@x)
        x+=P@cycle(level-1, Pt@(r-A@x))
        x+=.74*dinv*(r-A@x);x+=.74*dinv*(r-A@x)
        return x
    A=nested[-1][0]
    return sla.LinearOperator(A.shape,matvec=lambda v:cycle(n-1,v),dtype=np.float64)

def plate_test():
    # Dirichlet potentials on opposing z planes; all other walls insulating.
    # Plate capacitance is eps*A/L even for these anisotropic, nonuniform cells.
    axes=[np.array([0,.13,.4,1,2.3,4.]),np.array([0,.11,.9,1.95,3.]),np.array([0,.08,.25,.53,1.4,2.])]
    nx,ny,nz=map(len,axes); lab=np.full((nx,ny,nz),-2,dtype=int)
    lab[:,:,0]=0;lab[:,:,-1]=1;lab=lab.ravel()
    K=stencil(axes);i=np.flatnonzero(lab==-2);v=(lab==1).astype(float)
    v[i]=sla.spsolve(K[i,:][:,i],-(K@v)[i]);q=K@v
    num=float(np.sum(q[lab==1])*UM_TO_FF);ref=float(4*3/2*UM_TO_FF)
    e=float(v@q*UM_TO_FF)
    return {"capacitance_fF":num,"analytic_fF":ref,"relative_error":abs(num/ref-1),"energy_relative_error":abs(e/ref-1),"max_voltage_error":float(np.max(abs(v.reshape(nx,ny,nz)-axes[2][None,None,:]/2)))}

def dictionary(vals):
    return [[float(v) for v in row] for row in vals]

def solve(geom,cfg):
    ts=time.time();out=Path(cfg.output);out.mkdir(parents=True,exist_ok=True)
    names=[x["name"] for x in geom["electrodes"]];nd=len(names)
    logical=grids(geom,cfg.step,cfg.grading); nested=[]; prev_axes=None;previous=None;oldfree=None
    analytic=plate_test();assert analytic["relative_error"]<1e-10,analytic
    print("Analytic capacitor",analytic,flush=True)
    for level in range(cfg.max_level+1):
        ts0=time.time(); axes=edge_transform(logical,geom,cfg.edge_power); shape=tuple(map(len,axes)); nn=np.prod(shape);lab=labels(axes,geom).ravel()
        free=np.flatnonzero(lab==-2).astype(np.int32);metal=np.flatnonzero(lab>=0)
        K=stencil(axes);fixed=sp.csr_matrix((np.ones(len(metal)),(metal,lab[metal])),shape=(nn,nd))
        T=K@fixed; rhs=-T[free].toarray();del T
        A=K[free,:][:,free].tocsr(); diag=1/A.diagonal()
        P=Pt=lu=None
        if not level:lu=sla.splu(A.tocsc())
        else:
            p,q,r=map(prolong,prev_axes,axes);ptotal=sp.kron(p,sp.kron(q,r,format="csr"),format="csr")
            P=ptotal[free,:][:,oldfree].tocsr();Pt=P.T.tocsr();del ptotal
        nested.append((A,diag,P,Pt,lu));M=reader(nested)
        print("level",level,"shape",shape,"free unknowns",len(free),flush=True)
        v=np.zeros((nn,nd));v[metal,lab[metal]]=1.
        its=[];rels=[]
        for j in range(nd):
            count=[0]
            def tick(_): count[0]+=1
            if level==0:
                u=lu.solve(rhs[:,j]);info=0
            else:
                u,info=sla.cg(A,rhs[:,j],M=M,rtol=cfg.rtol,atol=0.,maxiter=cfg.maxiter,callback=tick)
            rel=float(np.linalg.norm(A@u-rhs[:,j])/np.linalg.norm(rhs[:,j]))
            print(" ",names[j],"cg",count[0],"resid",rel,flush=True)
            if info or rel>max(10*cfg.rtol,1e-10):raise RuntimeError((info,rel))
            v[free,j]=u;its.append(count[0]);rels.append(rel)
        q=K@v; C=np.stack([np.sum(q[lab==k],axis=0) for k in range(nd)])*UM_TO_FF*geom['permittivity_relative']
        ground=np.sum(q[lab==-1],axis=0)*UM_TO_FF*geom['permittivity_relative']
        q=K=None
        # Independent energy integral over every grid edge, including dual face area.
        grid=v.reshape(*shape,nd);ww=[dual_width(a) for a in axes]; gram=np.zeros((nd,nd))
        for d in range(3):
            ss=ww.copy(); ss[d]=1/np.diff(axes[d]);wg=(ss[0][:,None,None]*ss[1][None,:,None]*ss[2][None,None,:]).ravel()
            diff=np.diff(grid,axis=d).reshape(-1,nd)
            gram+=diff.T@(wg[:,None]*diff)
        gram*=UM_TO_FF*geom['permittivity_relative']
        iy=int(np.searchsorted(axes[1],0)); ya,yb=axes[1][iy-1:iy+1]
        w=(0.-ya)/(yb-ya);mid=(1.-w)*grid[:,iy-1,:,:]+w*grid[:,iy,:,:]
        np.savez_compressed(out/('field_y0_L%d.npz'%level),x_um=axes[0],z_um=axes[2],y_um=0.,voltages_V=mid,electrode_order=np.asarray(names))
        data={"platform":"Python/NumPy/SciPy electrode charge solution (no COMSOL numerical data)","order":names,"units":"fF","C":dictionary(C),"C_from_energy":dictionary(gram),
              "floating_sum_with_shield_fF":(np.sum(C,axis=0)+ground).tolist(),"ground_charge_by_drive_fC_at_1V":ground.tolist(),
              "minimum_eigenvalue_fF":float(np.linalg.eigvalsh(.5*(C+C.T))[0]),"largest_offdiagonal_fF":float(np.max(C[np.triu_indices(nd,1)])),
              "reciprocity_abs_fF":float(np.max(abs(C-C.T))),"energy_vs_charge_abs_fF":float(np.max(abs(gram-C))),
              "x_mirror_outer_island_diagonal_difference_fF":float(abs(C[0,0]-C[2,2])),
              "level":level,"nodes":shape,"unknowns":int(len(free)),"min_spacing_um":[float(np.min(np.diff(a))) for a in axes],"max_spacing_um":[float(np.max(np.diff(a))) for a in axes],
              "edge_grading_power":cfg.edge_power,"mesh_base_target_um":cfg.step,"mesh_base_sinusoid_amplitude":cfg.grading,"maxiter":cfg.maxiter,"cg_rtol":cfg.rtol,"iterations":its,"relative_residual":rels,
              "seconds":time.time()-ts0,"numpy":np.__version__,"scipy":scipy.__version__,"plate_validation":analytic,"elapsed_s":time.time()-ts}
        if previous is not None:
            data.update(max_fractional_mesh_change=float(np.max(abs((C-previous)/C))),
                        elementwise_fractional_mesh_change=dictionary(abs((C-previous)/C)))
        path=out/('C_L%d.json'%level);path.write_text(json.dumps(data,indent=2)+'\n')
        print("wrote",path, '\n',np.array2string(C,precision=10),'\nrelative change',data.get('max_fractional_mesh_change'), 'elapsed',data["elapsed_s"],flush=True)
        previous=C;prev_axes=axes;oldfree=free;logical=[refine(a) for a in logical]
        del v,grid,diff, wg, fixed, rhs
    return data

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry",default=HERE/"geometry.json");parser.add_argument("--output",default=HERE/"run")
    parser.add_argument("--step",type=float,default=.9,help="target base spacing in um (actual may vary)")
    parser.add_argument("--grading",type=float,default=.48,help="base grading toward conductor edge planes, 0<=a<1")
    parser.add_argument("--edge-power",type=float,default=1.,help="extra coordinate grading near each box/electrode face plane; 1=off")
    parser.add_argument("--max-level",type=int,default=2);parser.add_argument("--rtol",type=float,default=2e-11);parser.add_argument("--maxiter",type=int,default=250)
    cfg=parser.parse_args();assert 0<=cfg.grading<1 and cfg.step>0 and cfg.max_level>=0 and cfg.edge_power>=1
    solve(json.loads(Path(cfg.geometry).read_text()),cfg)

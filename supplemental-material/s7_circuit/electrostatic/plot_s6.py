#!/usr/bin/env python3
"""Draw Fig. S6 from the Python electrostatics and circuit outputs.

By default this script draws from the bundled reference outputs. To use
fresh outputs, pass --field-npz and --circuit-dir. The supplemental
reproduction driver runs the solver first and passes the fresh paths.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FormatStrFormatter, LogFormatterMathtext, NullLocator

INK='#263943'; AX='#657C89'; CORAL='#ef7c77'; SEA='#259bb6'; CORAL_INK='#c84c4a'; SEA_INK='#087c96'
SPECS=(('native','Retained',CORAL,'--','o'),('ideally_canceled','Canceled',SEA,'-','s'))

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load_inputs(field,geometry,circuit):
    geom=json.loads(geometry.read_text(encoding='utf8'))
    jf=circuit/'circuit_result.json'; result=json.loads(jf.read_text(encoding='utf8'))
    with np.load(field,allow_pickle=False) as d:
        x,z=d['x_um'],d['z_um']; y=float(d['y_um']); order=[str(v) for v in d['electrode_order']]
        volt=d['voltages_V'][:,:,order.index('left')]
    assert np.isclose(y,0) and volt.shape==(len(x),len(z)) and np.all(np.diff(x)>0) and np.all(np.diff(z)>0)
    ex,ez=np.gradient(volt,x,z)
    # -grad(V) changes the signs, not the magnitude. The slice contains Ex and Ez.
    mag=np.hypot(ex,ez)*1e6  # micrometres -> metres
    runs={}; inp={field.name:digest(field),geometry.name:digest(geometry),jf.name:digest(jf)}
    for tag,*_ in SPECS:
        raw=circuit/(tag+'_retention.csv'); series=np.genfromtxt(raw,delimiter=',',names=True)
        time=series['time_us']; pct=100*series['P_both_core']; case=result['cases'][tag]; sc=case['scattering']
        spectrum=np.asarray(sc['spectrum_relative'],dtype=float); cutoff=float(sc['rank_cutoff']); visible=int(sc['visible_order']); dark=int(sc['dark_count'])
        assert time.size==pct.size and time.size>1 and np.all(np.diff(time)>0)
        assert np.all(np.isfinite(time)) and np.all((pct>=-1e-9)&(pct<=100+1e-6))
        assert len(spectrum)>=10 and np.all(spectrum>0) and np.all(np.diff(spectrum)<=0) and np.isclose(spectrum[0],1)
        assert int((spectrum>cutoff).sum())==visible and visible==case['direct_dark_certificate']['exact_rank'] and dark==case['direct_dark_certificate']['dark_count']
        assert np.isclose(spectrum[5],sc['sigma6_relative'],rtol=1e-10,atol=0)
        runs[tag]=(time,pct,spectrum,cutoff,visible,dark); inp[raw.name]=digest(raw)
    assert runs['native'][3]==runs['ideally_canceled'][3]
    return geom,(x,z,mag,y),runs,inp

def style(ax):
    for spine in ax.spines.values():
        spine.set_color(AX);spine.set_linewidth(.65)
    ax.tick_params(direction='in',length=3.0,width=.65,color=AX,labelcolor=INK,pad=2.3)

def draw(field,geometry,circuit,out,preview=None,audit=None):
    geom,dat,runs,inp=load_inputs(field,geometry,circuit); x,z,mag,y=dat
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Liberation Sans','DejaVu Sans'],
             'font.size':8.0,'axes.labelsize':8.5,'axes.labelcolor':INK,'text.color':INK,
             'xtick.labelsize':7.4,'ytick.labelsize':7.4,'mathtext.fontset':'stixsans',
             'axes.unicode_minus':True,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
    fig=plt.figure(figsize=(178/25.4,61.74/25.4),dpi=160,facecolor='white')
    # Fixed widths reproduce the three-column Letter figure without stretching the field.
    a=fig.add_axes([.052,.347,.248,.489]); b=fig.add_axes([.389,.155,.265,.636]); c=fig.add_axes([.742,.155,.248,.636]);
    cb=fig.add_axes([.077,.220,.197,.035]);
    for left,letter,name in [(.010,'(a)','Electrostatic field'),(.333,'(b)','Pair retention at A'),(.670,'(c)','Loewner spectrum at A')]:
        fig.text(left,.943,letter,fontsize=9.5,fontweight='bold',ha='left',va='top')
        fig.text(left+.036,.943,name,fontsize=8.5,fontweight='bold',ha='left',va='top')
    # Plot the current Python field slice, preserving the source, quantity, log scale,
    # unit-aspect view, conductor outlines and original magma palette. Rasterize the
    # colour field only to avoid cell-edge hairlines in readers; everything else is vector.
    im=a.pcolormesh(x,z,mag.T,shading='auto',norm=LogNorm(120,2e6),cmap='magma',rasterized=True,linewidth=0,edgecolors='none',antialiased=False)
    for g in geom['electrodes']:
        X,Y,Z=g['min']; XX,YY,ZZ=g['max']
        if Y<=y<=YY:
            a.add_patch(Rectangle((X,Z),XX-X,ZZ-Z,facecolor='none',edgecolor='white',linewidth=.62))
    a.set(xlim=(x[0],x[-1]),ylim=(z[0],z[-1]),xticks=[-10,-5,0,5,10],yticks=[-4,0,4],xlabel=r'$x$ ($\mu$m)',ylabel=r'$z$ ($\mu$m)')
    a.set_aspect('equal');style(a);a.xaxis.labelpad=.2;a.yaxis.labelpad=.4
    color=fig.colorbar(im,cax=cb,orientation='horizontal',ticks=[1e3,1e4,1e5,1e6],format=LogFormatterMathtext(10))
    color.ax.xaxis.set_minor_locator(NullLocator());color.ax.tick_params(length=2.2,direction='in',width=.6,pad=1.3);color.outline.set_linewidth(.55);color.outline.set_edgecolor(AX)
    color.set_label(r'In-plane $|\mathbf{E}|$ (V/m)',labelpad=.2,fontsize=7.9)
    # (b) Overlay both unsmoothed retained/canceled time-series, with a true late-time zoom.
    bi=b.inset_axes([.354,.494,.586,.400]); style(b);style(bi)
    xmax=max(line[0][-1] for line in runs.values()); xmin_zoom=4.0
    late_vals=[]; main_lines={}; inset_lines={}; spectrum_lines={};
    for n,(tag,label,col,ls,mark) in enumerate(SPECS):
        time,pct,s,cut,visible,dark=runs[tag]; fill=col if tag=='native' else 'white'; zorder=4 if tag=='native' else 3
        kw=dict(color=col,lw=1.05,ls=ls,marker=mark,mfc=fill,mec=col,mew=.8,ms=3.1,zorder=zorder,dash_capstyle='butt')
        target=([3.05,6.55,9.20] if n==0 else [4.65,7.78,10.10]); markidx=[int(np.argmin(abs(time-u))) for u in target]
        main_lines[tag],=b.plot(time,pct,label=label,markevery=markidx,**kw)
        inset_lines[tag],=bi.plot(time,pct,markevery=([int(np.argmin(abs(time-u))) for u in ([4.75,6.95,9.18] if n==0 else [5.55,7.85,10.0])]),**{**kw,'ms':2.5,'lw':.85,'mew':.65})
        late_vals.extend(pct[time>=xmin_zoom]);
    b.set(xlim=(0,xmax),ylim=(0,103),xticks=[0,2,4,6,8,10],yticks=[0,25,50,75,100],xlabel=r'$t$ ($\mu$s)',ylabel=r'$P_{\mathrm{pair}}$ (%)');b.xaxis.labelpad=1.1;b.yaxis.labelpad=.5
    # Show the zoom source along the full time window, no visual rescaling of the data.
    late_min,late_max=min(late_vals),max(late_vals); gap=late_max-late_min
    bi.set(xlim=(xmin_zoom,xmax),ylim=(late_min-gap*.12,late_max+gap*.13),xticks=[4,7,10]);
    bi.yaxis.set_major_locator(FixedLocator(np.arange(np.ceil(late_min/.06)*.06,late_max+.005,.06)));bi.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    bi.tick_params(labelsize=6.3,length=2.2,pad=1.,width=.55);bi.spines[:].set_linewidth(.55)
    b.axvspan(xmin_zoom,xmax,ymin=.202,ymax=.239,facecolor='#dcebef',alpha=.7,edgecolor='none',zorder=.4)
    b.legend(loc='lower center',bbox_to_anchor=(.51,1.017),ncol=2,frameon=False,fontsize=7.4,handlelength=1.85,columnspacing=.91,handletextpad=.38,borderpad=0,labelspacing=0)
    # (c) First ten singular modes are shown, in the same rank window as the original.
    # The count uses all singular values from the estimator, not just those plotted.
    style(c);cutoff=runs['native'][3]; k=np.arange(1,11)
    c.axhspan(2e-18,cutoff,color='#eff4f6',zorder=0,lw=0);c.axvspan(5.71,6.29,facecolor='#e0edf1',lw=0,zorder=.4)
    c.axhline(cutoff,color='#5c6b73',lw=.8,ls=(0,(1.5,2)),zorder=1)
    for tag,lab,col,ls,mark in SPECS[::-1]:
        time,pct,s,cut,visible,dark=runs[tag]
        fill=col if tag=='native' else 'white';ms=3.3 if tag=='native' else 4.7
        spectrum_lines[tag],=c.semilogy(k,s[:10],color=col,lw=1.12,ls=ls,marker=mark,ms=ms,mfc=fill,mec=col,mew=(.5 if tag=='native' else .85),zorder=(4 if tag=='native' else 3))
        c.text(7.45,(2.55e-4 if tag=='native' else 2.1e-11),f'({visible}, {dark})',ha='left',va='center',fontsize=7.9,color=(CORAL_INK if tag=='native' else SEA_INK),fontweight='bold')
    c.set(xlim=(.58,10.58),ylim=(2e-18,14),xticks=[1,3,5,6,8,10],xlabel=r'$k$',ylabel=r'$\sigma_k/\sigma_1$');c.xaxis.labelpad=1.1;c.yaxis.labelpad=.4
    c.yaxis.set_major_locator(FixedLocator([1,1e-4,cutoff,1e-12,1e-16]));c.yaxis.set_major_formatter(LogFormatterMathtext(10));c.yaxis.set_minor_locator(NullLocator())
    # Assert that actual artists contain pristine run data (both the main panel and zoom).
    for tag,_,_,_,_ in SPECS:
        time,pct,sd,_,_,_=runs[tag]
        for line in (main_lines[tag],inset_lines[tag]):
            assert np.array_equal(line.get_xdata(),time) and np.array_equal(line.get_ydata(),pct)
        assert np.array_equal(spectrum_lines[tag].get_ydata(),sd[:10]);
    metadata={'Title':'Fig. S6 – Python electrostatics and circuit response','Subject':'Centered field slice, finite-time pair retention, and normalized Loewner spectrum'}
    out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(out,dpi=440,metadata=metadata)
    if preview:
        preview.parent.mkdir(parents=True,exist_ok=True);fig.savefig(preview,dpi=300)
    plt.close(fig)
    if audit:
        audit.parent.mkdir(parents=True,exist_ok=True)
        notes={'sources_sha256':inp,'width_mm':178,'field':'y=0 μm, left electrode 1 V: sqrt[(dV/dx)^2+(dV/dz)^2], V/m','field_grid_x_z':list(mag.shape),'c_visible_window_k':[1,10],'total_modes_for_rank':{k:len(v[2]) for k,v in runs.items()},'inset_time_us':[xmin_zoom,xmax],'cases':{tag:{'final_time_us':float(t[-1]),'final_retention_percent':float(p[-1]),'relative_sixth_sv':float(s[5]),'rank_cutoff':cut,'visible_order':visible,'dark_count':dark,'points':len(t)} for tag,(t,p,s,cut,visible,dark) in runs.items()},'artist_data_checked':True}
        audit.write_text(json.dumps(notes,indent=2,ensure_ascii=False)+'\n',encoding='utf8')

if __name__=='__main__':
    z=argparse.ArgumentParser(description=__doc__);z.add_argument('--data-dir',type=Path,default=Path(__file__).resolve().parent);z.add_argument('--field-npz',type=Path);z.add_argument('--geometry',type=Path);z.add_argument('--circuit-dir',type=Path);z.add_argument('--out',type=Path,default=Path('DeviceA.pdf'));z.add_argument('--preview',type=Path);z.add_argument('--audit',type=Path)
    v=z.parse_args();draw(v.field_npz or v.data_dir/'reference/field_y0_L3.npz',v.geometry or v.data_dir/'field/geometry.json',v.circuit_dir or v.data_dir/'reference/L3_circuit',v.out,v.preview,v.audit)

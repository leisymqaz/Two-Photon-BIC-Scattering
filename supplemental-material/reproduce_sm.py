"""Supplemental Material reproduction driver."""
from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('sm_results'))
    ap.add_argument('--only',nargs='+',choices=['s1_s2','s4','s5','s6','s7'],
                    default=['s1_s2','s4','s5','s6','s7'])
    ap.add_argument('--full-s4',action='store_true',
                    help='also re-synthesize Fig. 2 inputs, run the full scan and all 216 noisy S4 sweep pairs')
    args=ap.parse_args()
    o=args.out.resolve()
    if o.exists() and any(o.iterdir()):ap.error('choose a new or empty output directory')
    o.mkdir(parents=True,exist_ok=True)
    jobs={
      's1_s2':[('ports','s1_s2_ports/replay.py','--out',o/'s1_s2','--plot')],
      's4':[
        ('three_mode','s4_spectrum/reproduce_fig2.py','--output',o/'s4/three_mode',
         *(['--regenerate','--full'] if args.full_s4 else [])),
        ('regular_0438','s4_spectrum/reproduce_regular_0438.py','--output',o/'s4/regular_0438'),
        ('five_mode','s4_spectrum/reproduce_five_mode.py','--output',o/'s4/five_mode')],
      's5':[
        ('classification','s5_equivalence/run.py','--out',o/'s5/classification'),
        ('other_controls','s5_equivalence/reproduce_examples.py','--output',o/'s5/other_controls')],
      's6':[
        ('packet','s6_wavepacket/reproduce.py','--out',o/'s6','--plot'),
        ('monochromatic','s6_wavepacket/exact.py','--out',o/'s6'),
        ('sign_stability','s6_wavepacket/sign_stability.py','--out',o/'s6')],
    }
    if args.full_s4:
        jobs['s4'].append(('noise','s4_spectrum/noise_trial.py','--trials','24','--errors','1e-10','1e-8','1e-6',
                           '--raw-dir',o/'s4/noise_raw','--output',o/'s4/noise.json'))
    # S7 task is declared in the packed module and locally run by this wrapper.
    if 's7' in args.only:
        from json import loads
        source=HERE/'s7_circuit'/'entrypoint.json'
        tasks=loads(source.read_text(encoding='utf-8'))
        jobs['s7']=[(name,'s7_circuit/'+script,*[v.replace('{out}',str(o/'s7')) for v in argv])
                    for name,script,argv in tasks]
    with tempfile.TemporaryDirectory(prefix='q059-sm-mpl-') as cache:
        env=dict(os.environ,MPLCONFIGDIR=cache,MPLBACKEND='Agg',
                 PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1',PYTHONOPTIMIZE='0',
                 OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        for group in dict.fromkeys(args.only):
            for name,script,*cmd in jobs[group]:
                print(f'{group}/{name}: running',flush=True)
                start=time.monotonic()
                log=o/f'{group}_{name}.log'
                with log.open('w',encoding='utf-8') as fh:
                    r=subprocess.run([sys.executable,str(HERE/script),*map(str,cmd)],
                                     cwd=HERE,stdout=fh,stderr=subprocess.STDOUT,env=env)
                if r.returncode:
                    print(log.read_text(encoding='utf-8',errors='replace')[-4000:],file=sys.stderr)
                    raise SystemExit(f'{group}/{name}: failed, see {log}')
                print(f'{group}/{name}: PASS ({time.monotonic()-start:.1f} s)',flush=True)


if __name__=='__main__':
    main()

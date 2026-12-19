"""Recompute the Q059 S7 numerical trial without COMSOL or archived solutions."""
from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--level',type=int,default=3,choices=[0,1,2,3])
    a=p.parse_args(); o=a.out.resolve()
    if o.exists() and any(o.iterdir()):p.error('--out must be new or empty')
    o.mkdir(parents=True,exist_ok=True)
    f=o/'field'; c=o/'circuit'
    commands=[
        ('field/solve_field.py','--geometry',HERE/'field/geometry.json','--max-level',a.level,'--output',f),
        ('circuit/circuit.py',f/f'C_L{a.level}.json',c,'--dynamics','--ports'),
        ('plot_s6.py','--field-npz',f/f'field_y0_L{a.level}.npz','--geometry',HERE/'field/geometry.json','--circuit-dir',c,'--out',o/'Fig_S6.pdf','--audit',o/'Fig_S6_audit.json')
    ]
    with tempfile.TemporaryDirectory(prefix='q059_s7_mpl_') as mpl:
        e=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
               MPLCONFIGDIR=mpl,MPLBACKEND='Agg',PYTHONOPTIMIZE='0',PYTHONDONTWRITEBYTECODE='1')
        for i,(script,*args) in enumerate(commands,1):
            print(f'{i}/3 {script}',flush=True)
            subprocess.run([sys.executable,str(HERE/script),*map(str,args)],cwd=HERE,env=e,check=True)
    print('Outputs:',o)

if __name__=='__main__': main()

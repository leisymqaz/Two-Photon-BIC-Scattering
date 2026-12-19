"""Run the reproducibility checks for Q059 D08.5 from an extracted bundle."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('results'),
                   help='output directory (created; must be empty)')
    p.add_argument('--only', nargs='+', choices=['fig1','fig2','fig3'],
                   default=['fig1','fig2','fig3'])
    p.add_argument('--full-fig2', action='store_true',
                   help='also recompute all 650 eigenvalue-curve points in Fig. 2(d)')
    p.add_argument('--regenerate-fig2', action='store_true',
                   help='re-synthesize the six Fig. 2 clean scattering inputs before decoding')
    a = p.parse_args()
    out = a.out.resolve()
    if out.exists() and any(out.iterdir()):
        p.error('output directory already contains files; choose a fresh path')
    out.mkdir(parents=True, exist_ok=True)
    launch = {
        'fig1': ['fig1/replay.py','--out',str(out/'fig1'),'--plot'],
        'fig2': ['fig2/reproduce_fig2.py','--output',str(out/'fig2')],
        'fig3': ['fig3/run.py','--out',str(out/'fig3')],
    }
    if a.full_fig2:
        launch['fig2'].append('--full')
    if a.regenerate_fig2:
        launch['fig2'].append('--regenerate')
    with tempfile.TemporaryDirectory(prefix='q059_mpl_') as tmp:
        env = dict(os.environ, MPLCONFIGDIR=tmp, MPLBACKEND='Agg',
                   OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   PYTHONDONTWRITEBYTECODE='1', PYTHONOPTIMIZE='0',
                   PYTHONIOENCODING='utf-8')
        for name in dict.fromkeys(a.only):
            script,*args = launch[name]
            start=time.monotonic()
            print(f'{name}: running', flush=True)
            dest=out/f'{name}.log'
            with dest.open('w',encoding='utf-8') as log:
                result=subprocess.run([sys.executable, str(HERE/script), *args],
                                      cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                print(dest.read_text(encoding='utf-8',errors='replace')[-3500:],file=sys.stderr)
                raise SystemExit(f'{name}: failed; see {dest}')
            print(f'{name}: PASS ({time.monotonic()-start:.1f} s); {dest}', flush=True)


if __name__ == '__main__':
    main()

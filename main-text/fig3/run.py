#!/usr/bin/env python3
"""Recompute D08.5 Fig. 3 / S5 from the shipped sources. See README.md."""
from argparse import ArgumentParser
from csv import writer
import hashlib
import json
import os
from pathlib import Path
from subprocess import run
import sys
import tempfile

HERE = Path(__file__).resolve().parent

def check(condition, description):
    if not condition:
        raise RuntimeError(description)

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('fig3_output'), help='New/empty results directory')
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error('--out must be empty; no files were overwritten')
    out.mkdir(parents=True, exist_ok=True)
    originals = {
        'fig3.py':'97269ccec0b9067174c99c5734a8c1d8adff6663aac69a42b6d1f0679391baa6',
        'fiber_replay.py':'d18c24464da4cbee910ec1f40a0885f057adda1d81fe4f437705e837e0ce8ed9',
        'reference/Fig3.pdf':'9e77fcf7bd66eb2b0e7911a70d2c2533e9069e6deec76f64cbcc54668ded8bd6'}
    for name, expected in originals.items():
        check(hashlib.sha256((HERE/name).read_bytes()).hexdigest() == expected, f'Unexpected source/reference hash: {name}')
    with tempfile.TemporaryDirectory(prefix='q059-fig3-') as tmp:
        env = dict(os.environ, MPLCONFIGDIR=tmp, MPLBACKEND='Agg', OPENBLAS_NUM_THREADS='1',
                   PYTHONOPTIMIZE='0', PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8')
        def execute(name, logfile, *argv):
            p=run([sys.executable,str(HERE/name),*map(str,argv)],cwd=tmp,env=env,capture_output=True,encoding='utf-8')
            (out/logfile).write_text(p.stdout,encoding='utf-8')
            if p.returncode:
                raise SystemExit(f'{name} failed ({p.returncode}):\n{p.stderr}\n{p.stdout}')
            if p.stderr:
                print(p.stderr.strip(),file=sys.stderr)
        execute('fig3.py','figure_log.txt','--output',out/'Fig3_recomputed.pdf','--audit',out/'fig3_numeric.json')
        execute('fiber_replay.py','exact_certificate.txt')
        execute('s5_entries.py','s5_entries.txt')
    cert = (out/'exact_certificate.txt').read_text(encoding='utf-8').splitlines()
    check(cert == (HERE/'expected/exact_certificate.txt').read_text(encoding='utf-8').splitlines(),
          'Exact certificate text differs from pinned reference; check SymPy version and symbolic output')
    d=json.loads((out/'fig3_numeric.json').read_text(encoding='utf-8'))
    observed={tuple(b['signs']):b for b in d['branches']}
    check(len(observed)==4 and len(d['residues'])==10,'Unexpected dimensions')
    for signs,b in observed.items():
        check(b['dark_energy']==0.5 and b['multiplicity']==1 and b['one_sided_j']==[1,2],f'Dark count: {signs}')
        check(b['rank']==(2 if signs[0]==signs[1] else 3),f'Natural rank: {signs}')
    for k in ['compressed_resolvent_max_difference','common_dark_unitary_error']:
        check(d[k]<1e-10,k)
    check(sum(r['visible_rank']==1 for r in d['residues'])==9 and
          any(r['energy']==0.5 and r['visible_rank']==0 for r in d['residues']),'Boundary residue ranks')
    with (out/'branches.csv').open('w',newline='',encoding='utf-8') as f:
        w=writer(f); w.writerow(['eta1','eta2','phase1_rad','phase2_rad','dark_E_over_Delta','N_BIC','I_B_left','I_B_right','natural_rank','nu1','nu2','nu3','nu4','purity'])
        for b in d['branches']:
            w.writerow([*b['signs'],*b['phases_rad'],b['dark_energy'],b['multiplicity'],*b['one_sided_j'],b['rank'],*b['occupations'],b['normalized_purity']])
    with (out/'residues.csv').open('w',newline='',encoding='utf-8') as f:
        w=writer(f);w.writerow(['energy_over_Delta','visible_rank','row_1based','column_1based','real_residue'])
        for r in d['residues']:
            for i,row in enumerate(r['tile'],1):
                for j,val in enumerate(row,1):
                    w.writerow([r['energy'],r['visible_rank'],i,j,val])

    print('PASS: four sign realizations, one BIC at E/Delta = 1/2 in each; ranks 2,3,2,3 in figure order.')
    print('PASS: nine bright residues, dark residue absent at E/Delta = 1/2; exact classification certificate matches.')
    print('Outputs:', out)

if __name__=='__main__':
    main()

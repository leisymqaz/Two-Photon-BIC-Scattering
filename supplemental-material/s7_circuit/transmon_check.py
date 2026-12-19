"""Independent reproduction of Eq. (S50) and the auxiliary-linewidth budget."""
import json,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here/'transmon'),str(here/'escape')]
import twochips
import leakage

def check(out):
    d=twochips.execute()
    a,b=d['A'],d['plus']
    r=a['r'][:3];u=a['U_MHz'][:3]
    np.testing.assert_allclose((1-r*r)*(32.30-2*np.diag(a['one_MHz'])[:3])-95*r*r,u,atol=2e-7)
    np.testing.assert_allclose(u,[-96.037,-91.990,-95.035],atol=0.001,rtol=0)
    assert (int(a['visibility_2']),int(b['visibility_2']))==(9,10)
    assert (int(a['visibility_1']),int(b['visibility_1']))==(4,4)
    assert b['max_1p_abs_error_MHz']<1e-7 and a['eigen_residual_MHz']<1e-7
    assert abs(b['U_MHz'][0]-u[0]-19)<1e-6
    capmin=min(float(np.min(-q['C_fF'][np.triu_indices(4,1)])) for q in (a,b))
    assert abs(capmin-.000714)<1e-6
    x=leakage.X; y=leakage.Y; s=leakage.s0
    assert np.linalg.norm(x@leakage.w0)<1e-13 and np.linalg.matrix_rank(x)==2
    lim=float(np.sqrt(.01*np.linalg.norm(y)**2/(2*s*s*np.linalg.norm(x,2)**2)))
    assert .01218 < lim < .01220
    ans={'Kerr_A_MHz':u.tolist(),'r_A':r.tolist(),'site1_control_shift_MHz':float(b['U_MHz'][0]-u[0]),
         'one_excitation_ranks':[int(a['visibility_1']),int(b['visibility_1'])],
         'pair_ranks':[int(a['visibility_2']),int(b['visibility_2'])],
         'minimum_mutual_capacitance_fF':capmin,
         'pair_eigen_residual_MHz':float(a['eigen_residual_MHz']),
         'one_particle_block_difference_MHz':float(b['max_1p_abs_error_MHz']),
         'sufficient_auxiliary_transverse_fraction_for_10kHz':lim}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(ans,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(ans,indent=2))

if __name__=='__main__':check(Path(sys.argv[1]))

"""Run both public Figure 4 stages without historical timestamp dependencies."""
from pathlib import Path
import tempfile
import numpy as np
from tools import figure4_stage1_object_transfer as first
from tools import figure4_stage2_2_four_architecture_edge as second
from tools import figure4_final_layout_verified as final

def main():
    out = Path('public_outputs/figure4').resolve()
    out.mkdir(parents=True, exist_ok=True)
    job = Path(tempfile.mkdtemp(dir=out))
    first.EVIDENCE_ROOT = job / 'stage1'
    first.main()
    second.STAGE1_NPZ, = first.EVIDENCE_ROOT.glob('*/figure4_stage1_arrays.npz')
    second.EVIDENCE_ROOT = job / 'stage2'
    second.main()
    archive, = second.EVIDENCE_ROOT.glob('*/figure4_stage2_2_arrays.npz')
    with np.load(archive) as actual, np.load(final.STAGE22_NPZ) as expected:
        for profile in 'ABCD':
            k = profile + '_R'
            print(k, np.max(np.abs(actual[k]-expected[k])), flush=True)
            np.testing.assert_allclose(actual[k],expected[k],atol=1e-10,rtol=1e-8)
    final.STAGE22_NPZ = archive
    final.STAGE22_ESF = archive.with_name('figure4_stage2_2_esf_profiles.csv')
    final.run(job / 'layout')

if __name__ == '__main__':
    main()

"""Local-only quantitative audit of the nonzero axial groups. No image output."""
import argparse, csv
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
import tifffile

ROOT = Path(__file__).resolve().parents[1]
PUB = ROOT / 'revision/REV-02_4d_Final_Publication_Package'
GROUPS = [(4.8, '9_310mm', 7), (7.16, '10_490mm', 5), (11.62, '12_722mm', 4)]


def fit(frame, radius):
    # Band-pass to reduce smooth illumination. Sample both axes at 52 um.
    high = gaussian_filter(frame, 1.5) - gaussian_filter(frame, 16)
    y,x = (np.indices(frame.shape)[:,::4,::4] - 192)*0.013
    use = (x*x+y*y <= radius**2)
    x,y,v = x[use],y[use],high[::4,::4][use]
    v = (v-v.mean())/v.std()
    basis = 2*np.pi*np.array([x*x+y*y, x*x-y*y, 2*x*y, x, y])
    def objective(t):
        wave = v*np.exp(1j*(t@basis))
        a = wave.mean()
        return -abs(a)**2, 2*(a.conjugate()*(basis@wave)/len(v)).imag
    starts = [[k,0,0,0,0] for k in np.arange(.12,1.51,.06)]
    best = min((minimize(objective,t,jac=True,method='L-BFGS-B',
                         bounds=[(.05,1.8),(-.35,.35),(-.35,.35),(-1,1),(-1,1)])
                for t in sorted(starts,key=lambda t:objective(t)[0])[:5]),key=lambda r:r.fun)
    if not best.success:
        raise RuntimeError(best.message)
    k,a,b,_,_ = best.x
    return k, np.hypot(a,b), -best.fun


def main(folder):
    with (PUB/'REV02_4d_CROP_BOUNDARIES.csv').open() as f:
        regions = {float(r['delta_mm']):r for r in csv.DictReader(f) if r['modality']=='experimental'}
    print('nominal_mm,filename_shift_mm,n,radius_mm,simulation,measurement,ratio,measurement_anisotropy,sim_score,exp_score')
    for dz, suffix, n in GROUPS:
        files = sorted(folder.glob('*'+suffix+'*.tif'))
        assert len(files)==n, files
        raw = np.stack([tifffile.imread(p) for p in files])
        assert raw.shape==(n,411,453)
        r = regions[dz]
        y,x = int(r['y0_px']),int(r['x0_px'])
        exp = raw.mean(axis=0)[y:y+385,x:x+385]
        sim = np.load(PUB/'final_publication_figure6b/sim_intensity_arrays_dL0'/('array_sim_H1_dL0_dz'+f'{dz:.3f}'.replace('.','p')+'.npy'))
        assert exp.shape==sim.shape==(385,385)
        for radius in (2.,2.25,2.49):
            s,_,ss = fit(sim.astype(float),radius)
            e,an,es = fit(exp,radius)
            print(','.join(f'{v:.7g}' for v in (dz,float(suffix[:-2].replace('_','.'))-6.91,n,radius,s,e,e/s,an,ss,es)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    main(parser.parse_args().folder)

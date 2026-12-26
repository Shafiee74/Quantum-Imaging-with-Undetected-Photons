"""Reproduce the Figure 5 drift sensitivity from the public frame table."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT/'revision/REV-03_3_Figure5_Final_Quantitative_Assessment/REV03_3_CORRECTED_FRAME_MANIFEST.csv'


def main():
    out = ROOT/'public_outputs/frame_audit'
    out.mkdir(parents=True,exist_ok=True)
    with TABLE.open() as f:
        rows=[r for r in csv.DictReader(f) if r['condition']=='no_object' and r['include_primary']=='True']
    fig,axes=plt.subplots(2,2,figsize=(10,6),layout='constrained',sharey=True)
    means=[]
    with (out/'frames.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['mirror_um','clock_time','seconds_since_group_start','roi_mean_adu_per_pixel'])
        for ax,z in zip(axes.flat,[0,25,50,75]):
            group=sorted((r for r in rows if float(r['nominal_mirror_um'])==z),key=lambda r:r['file_name'])
            clock=[Path(r['file_name']).stem.split('_')[-1].replace('.',':') for r in group]
            seconds=np.array([sum(int(v)*a for v,a in zip(t.split(':'),(3600,60,1))) for t in clock])
            seconds-=seconds[0]
            vals=np.array([float(r['roi_mean_intensity']) for r in group])
            means.append(vals.mean())
            writer.writerows(zip([z]*len(vals),clock,seconds,vals))
            ax.scatter(seconds,vals,color='#075d72',s=34)
            ax.axhline(means[-1],color='#64748b',ls='--',label='All-frame mean')
            if z==75:
                if len(vals)!=12 or clock[5]!='12:48:14': raise ValueError('Check acquisition split')
                ax.scatter(seconds[5:],vals[5:],color='#bb4b19',s=34)
                for sl in [slice(None,5),slice(5,None)]:
                    ax.hlines(vals[sl].mean(),seconds[sl][0],seconds[sl][-1],color='black')
            ax.set_title(f'{z} µm   |   n = {len(vals)}   |   start {clock[0]}',fontsize=11)
            ax.spines[['top','right']].set_visible(False)
    axes[0,0].legend(frameon=False)
    fig.supxlabel('Seconds from first frame in each group')
    fig.supylabel('Object-free ROI mean (ADU/pixel)')
    fig.savefig(out/'frame_drift.pdf')
    fig.savefig(out/'frame_drift.png',dpi=180)
    phase=4*np.pi*np.array([0,25,50,75])/1.55
    X=np.column_stack([np.ones(4),np.cos(phase),np.sin(phase)])
    predicted=X[-1]@np.linalg.solve(X[:3],means[:3])
    print('Group means',means,'predicted at 75',predicted)
    for group in (vals,vals[:5],vals[5:]):
        v=means[:3]+[group.mean()]
        print(len(group),group.mean(),predicted-group.mean(),(max(v)-min(v))/(max(v)+min(v)))


if __name__=='__main__':
    main()

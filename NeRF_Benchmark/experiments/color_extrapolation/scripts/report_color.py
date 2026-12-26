"""Summarize explicit run directories. No fitting or test-based parameter selection."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import imageio_ffmpeg as ff

root=Path(__file__).resolve().parents[1]


def panel(items,path):
    fig,axes=plt.subplots(len(items),len(items[0]),squeeze=False,
                          figsize=(2.6*len(items[0]),2.7*len(items)))
    for row,entries in zip(axes,items):
        for ax,(label,filename,crop) in zip(row,entries):
            with Image.open(filename) as img:
                w,h=img.size
                if crop:
                    img=img.crop((w//4,h//4,3*w//4,3*h//4))
                ax.imshow(img,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
            ax.set_title(label,fontsize=9)
            ax.axis('off')
    fig.tight_layout()
    fig.savefig(path,dpi=140)
    plt.close(fig)


def plot_series(records,x,y,path):
    fig,ax=plt.subplots(figsize=(8,5))
    for name in records[0]['metrics']:
        bins={}
        for r in records:
            angle=5*round(r[x]/5)
            bins.setdefault(angle,[]).append(r['metrics'][name][y])
        ax.plot(sorted(bins),[np.mean(bins[k]) for k in sorted(bins)],'.-',label=name)
    ax.set(xlabel=x+' (5 degree bins)',ylabel=y)
    ax.legend(fontsize=7,ncol=3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def report(run,video):
    manifest=json.loads((run/'manifest.json').read_text())
    dest=root/'figures'/run.parent.name/run.name
    dest.mkdir(parents=True,exist_ok=True)
    paths=sorted(run.glob('*/record.json'))
    records=[json.loads(p.read_text()) for p in paths]
    mode=manifest['args']['mode']
    expected=6*manifest['args']['azimuths'] if mode=='orbit' else len(manifest['ids'][mode])
    if len(paths)!=expected or not paths:
        raise ValueError(f'Incomplete evaluation at {run}')
    rows=[dict(frame=r['frame'],elevation=r['elevation'],gap=r['nearest_elevation_gap'],
               variant=k,**r['geometry'],**v) for r in records for k,v in r['metrics'].items()]
    with (dest/'views.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    names=list(records[0]['metrics'])
    summary={k:{m:float(np.mean([r['metrics'][k][m] for r in records]))
                for m in records[0]['metrics'][k]} for k in names}
    (dest/'means.json').write_text(json.dumps(summary,indent=2))
    if mode=='val' and 'point10' in names:
        choices={family:max([k for k in names if k.startswith(family)],
                            key=lambda k:summary[k]['fg_psnr']) for family in ['range','point']}
        (dest/'validation_choices.json').write_text(json.dumps(choices,indent=2))
    if mode!='orbit':
        for key in ['psnr','lpips']:
            for x in ['elevation','nearest_elevation_gap']:
                plot_series(records,x,key,dest/f'{key}_{x}.png')
        worst=min(range(len(records)),key=lambda i:records[i]['metrics']['baseline']['fg_psnr'])
        panel([[(k,paths[worst].parent/(k+'.png'),True) for k in ['gt']+names[:4]]],
              dest/'worst_baseline_center_crop.png')
        subset=np.linspace(0,len(paths)-1,min(len(paths),6),dtype=int)
    else:
        subset=list(range(0,len(paths),manifest['args']['azimuths']))
    panel([[(f"{k} {records[i]['elevation']:.1f}°",paths[i].parent/(k+'.png'),False)
            for i in subset] for k in names],dest/'comparison.png')
    first=paths[0].parent
    panel([[(k,first/(k+'.png'),False) for k in ['baseline','gray','opacity','depth']]],
          dest/'geometry.png')
    if len(names)>1:
        panel([[(k,first/(k+'_change.png'),False) for k in names[1:5]]],dest/'change.png')
    if (first/'sensitivity.npz').exists():
        with np.load(first/'sensitivity.npz') as z:
            fig,ax=plt.subplots(2,3,figsize=(13,7))
            for j in range(3):
                ax[0,0].plot(z['degrees'],z['rgb'][:,0,j],color='rgb'[j])
            ax[0,0].set_title('First selected point RGB')
            for j,key in enumerate(['change','derivative'],1):
                ax[0,j].plot(z['degrees'],z[key].mean(1))
                ax[0,j].set_title('Mean '+key)
            ax[1,0].hist(z['variance'].mean(1))
            ax[1,0].set_title('RGB variance across elevations')
            grid=np.full(np.asarray(Image.open(first/'opacity.png')).shape,np.nan)
            grid.flat[z['pixels']]=z['derivative'].mean(0)
            ax[1,1].imshow(grid,cmap='inferno')
            ax[1,1].set_title('Mean sensitivity (sampled pixels)')
            ax[1,2].imshow(Image.open(first/'baseline.png'))
            fig.tight_layout()
            fig.savefig(dest/'sensitivity.png')
            plt.close(fig)
    if video and mode=='orbit':
        target=root/'videos'/run.parent.name
        target.mkdir(parents=True,exist_ok=True)
        for level in range(6):
            files=[p for p in paths if p.parent.name.startswith(f'orbit_{level}_')]
            writer=None
            try:
                for p in files:
                    frames=[np.asarray(Image.open(p.parent/(k+'.png')).convert('RGB')) for k in names]
                    frame=np.concatenate(frames,axis=1)
                    h,w=frame.shape[:2]
                    if writer is None:
                        writer=ff.write_frames(str(target/f'{run.name}-{level}.mp4'),
                            (w,h+h%2),fps=3,macro_block_size=1)
                        writer.send(None)
                    writer.send(np.pad(frame,((0,h%2),(0,0),(0,0))).tobytes())
            finally:
                if writer is not None:
                    writer.close()
    return records[0],first


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('runs',nargs='+',type=Path)
    parser.add_argument('--video',action='store_true')
    args=parser.parse_args()
    matches=[]
    for path in args.runs:
        if (path/'history.json').exists():
            data=json.loads((path/'history.json').read_text())
            fig,ax=plt.subplots(1,2,figsize=(9,4))
            for a,key in zip(ax,['loss','val_psnr']):
                a.plot([r['step'] for r in data if key in r],[r[key] for r in data if key in r])
                a.set(xlabel='Updates',ylabel=key)
            fig.tight_layout()
            fig.savefig(path/'curves.png')
            plt.close(fig)
        else:
            matches.append(report(path,args.video))
    if len(matches)>1:
        if not all(np.allclose(r['camera'],matches[0][0]['camera']) for r,_ in matches):
            raise ValueError('Different physical cameras')
        panel([[(f'{p.parent.parent.name} {p.parent.name.split("-")[0]} {k}',p/(k+'.png'),False)
                for k in ['baseline','gray','opacity','depth']] for _,p in matches],
              root/'figures'/matches[0][1].parent.parent.name/'checkpoints.png')


if __name__=='__main__':
    main()

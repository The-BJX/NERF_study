"""Inference ablation only. Same hierarchical integration with zero density outside the cube."""
from g_source import *
import csv
from learning import restore
if __name__=='__main__':
    lock=b.acquire()
    with (R/'clipped.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['scene','tag','mode','iou','bg','fg','psnr','fgpsnr'])
        for name in sources:
            for tag in tags:
                for mode in (['original','direct','mse','tau'] if tag=='G3' else ['original']):
                    scene=setup(name,tag,True)
                    folder=R/f'{name}-{tag}-{mode}'
                    if mode!='original':restore(scene.model,load(folder/'grid.pt'))
                    D=scene.D
                    scene.filter=lambda x: ((x>=D.lo)&(x<=D.hi)).all(-1)
                    dest=folder/'clipped'
                    dest.mkdir(exist_ok=True)
                    r=measure(scene,'test',dest)
                    w.writerow([name,tag,mode,*[r[k] for k in ['iou','bg','fg','psnr','fgpsnr']]])

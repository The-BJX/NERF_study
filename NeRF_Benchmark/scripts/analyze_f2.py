"""Run from NeRF_Benchmark. Audit saved F2 outputs without training."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
root=Path('experiments/track_f2')
targets=['newcap_v1','lego','hotdog']
names=['Scratch','P2','Chair','Materials','Geometry','Appearance','Designed pair','Drums + Ficus']
keys='fg_psnr psnr ssim lpips iou leak ms seconds val300 val1000 val3000'.split()
data=np.empty((3,3,8,len(keys)))
count=0
fig,axes=plt.subplots(3,9,figsize=(17,6))
for i,target in enumerate(targets):
    for j,seed in enumerate(range(206,209)):
        for k in range(8):
            folder=root/f'{target}-{seed}-F{k}'
            r=json.loads((folder/'result.json').read_text())
            h=json.loads((folder/'history.json').read_text())
            assert (r['target'],r['settings']['seed'],r['variant'])==(target,seed,f'F{k}')
            assert (folder/'weights.pt').stat().st_size>0
            assert [v['step'] for v in h]==list(range(3001))
            frames=[v['frame'] for v in h[1:]]
            ids=r['ids']
            if not k: ref=frames,ids
            assert ref==(frames,ids) and set(frames)<=set(ids['train'])
            assert not set(ids['train'])&set(ids['val']+ids['test'])
            assert [v['index'] for v in r['views']]==ids['test']
            count+=len(r['views'])
            m={key:np.mean([v[key] for v in r['views']]) for key in keys[:7]}
            assert all(np.isclose(v,r['metrics'][key]) for key,v in m.items())
            m.update(seconds=r['seconds'],**{'val'+str(v['step']):v['val'] for v in h if 'val' in v})
            data[i,j,k]=[m[key] for key in keys]
            if j==0:
                path=Path('results/images')/r['id']/str(ids['test'][0])
                axes[i,k+1].imshow(Image.open(path/'rgb.png'))
                if k==0: axes[i,0].imshow(Image.open(path/'gt.png'))
assert np.isfinite(data).all()
print('views',count)
for ax in axes.flat: ax.set(xticks=[],yticks=[])
for ax,title in zip(axes[0],['Reference']+names): ax.set_title(title)
for ax,title in zip(axes[:,0],targets): ax.set_ylabel(title)
fig.tight_layout()
fig.savefig(root/'views.png',dpi=140)
with (root/'comparison.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['target','variant','name']+[key+s for key in keys for s in ('','_sd','_vs_P2','_vs_scratch')])
    for title,a in zip(targets+['equal_scene_mean'],[*data,data.mean(0)]):
        mu=a.mean(0)
        for k in range(8):
            w.writerow([title,f'F{k}',names[k],*np.stack([mu[k],a[:,k].std(0,ddof=1),mu[k]-mu[1],mu[k]-mu[0]],1).flatten()])
print(np.round(np.column_stack([data.mean(1)[:,:,0].T,data.mean((0,1))[:,[0,2,3,4,5,8,7]]]),4))
print('paired F6-P2',np.round(data[:,:,6,0]-data[:,:,1,0],3))
print('iou',np.round(data.mean(1)[:,[0,1,4,6,7],4],3))
fig,ax=plt.subplots(1,3,figsize=(12,3.8))
for i,a in enumerate(ax):
    a.errorbar(data[i,:,:,0].mean(0),range(8),xerr=data[i,:,:,0].std(0,ddof=1),fmt='o',capsize=3)
    a.axvline(data[i,:,1,0].mean(),ls='--',color='gray')
    a.set(title=targets[i],xlabel='Foreground PSNR (dB)')
    a.set_yticks(range(8),names if not i else ['']*8)
    a.invert_yaxis()
fig.tight_layout()
fig.savefig(root/'quality.png',dpi=160)

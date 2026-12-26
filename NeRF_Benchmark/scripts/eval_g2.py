"""Re-render all 24 frozen endpoints. Check split and pairing before reporting."""
from run_g2 import *
import json
import numpy as np
from skimage.metrics import structural_similarity
import lpips
@t.no_grad()
def evaluate():
    metric=lpips.LPIPS(net='vgg',verbose=False).cuda().eval()
    ref={}
    for name,tag,loss in cells():
        p=folder(name,tag,loss)
        result=json.loads((p/'result.json').read_text())
        match=[result[k] for k in ('frames','pixels','grid')]
        assert match==ref.setdefault(name,match) and len(result['frames'])==3000
        dest=R/(p.name+'-eval.json')
        if dest.exists():continue
        scene=setup(name,tag)
        D=scene.D
        assert set(result['frames'])<=set(D.ids['train'])
        assert result['test']['ids']==D.ids['test'] and not set(D.ids['test'])&set(D.ids['val']+D.ids['train'])
        assert all(r['ids']==D.ids['val'][:4] for r in result['history'])
        grid=load(p/'grid.pt')
        assert list(grid)==['net.encoder.params']
        restore(scene.model,grid)
        rows=[]
        for i in D.ids['test']:
            gt,_=D.image(i,'test')
            rgb=scene.render(D.C[i])[0]
            lp=metric(rgb.permute(2,0,1)[None]*2-1,gt.permute(2,0,1)[None]*2-1)
            ss=structural_similarity(rgb.cpu().numpy(),gt.cpu().numpy(),data_range=1,channel_axis=2,gaussian_weights=True,use_sample_covariance=False)
            rows.append(dict(index=i,ssim=float(ss),lpips=float(lp),psnr=float(-10*(rgb-gt).square().mean().log10())))
        assert np.allclose([r['psnr'] for r in rows],[r[3] for r in result['test']['views']],atol=.002)
        b.write(dest,rows)
        print(p.name,flush=True)
if __name__=='__main__':
    lock=b.acquire()
    evaluate()

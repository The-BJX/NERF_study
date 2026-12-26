"""Aggregate all test views and show equally spaced camera IDs."""
from show_motion import *
from show_charts import dump
root=E/'signed_color'
kinds=['baseline','residual','finetune']
lines=[];per=[]
for scene,title in scenes.items():
    p=root/scene
    if not (p/'finetune/result.json').exists():continue
    scores=[]
    for kind in kinds:
        q=p/kind
        r=json.loads((q/'result.json').read_text())
        v=json.loads((q/'fit.json').read_text()) if kind!='baseline' else dict(steps=0,seconds=0,parameters=0,validation=json.loads((p/'selection.json').read_text())[r['baseline']])
        scores.append(r)
        delta={k:r['metrics'][k]-scores[0]['metrics'][k] for k in ['psnr','fg_psnr','ssim','lpips']}
        wins=sum(a['psnr']>b['psnr'] for a,b in zip(r['views'],scores[0]['views']))
        lines.append(dict(scene=scene,kind=kind,source=r['baseline'],steps=v['steps'],seconds=v['seconds'],parameters=v['parameters'],validation=v['validation'],**r['metrics'],**{'change_'+k:x for k,x in delta.items()},wins=wins,total=len(r['views'])))
        per.extend(dict(scene=scene,kind=kind,**a) for a in r['views'])
    frames=[]
    ids=r['ids']['test']
    for j in np.linspace(0,len(ids)-1,24,dtype=int):
        i=ids[j]
        im,d=canvas(title+'   /   Can a second field correct color?',f'Unseen camera {i}     •     Fixed geometry     •     Peak signal-to-noise ratio for this image',1160,721)
        paths=[P('results/images')/z['id']/str(i) for z in scores]
        ref=np.asarray(Image.open(paths[0]/'gt.png')).astype(float)
        pred=[np.asarray(Image.open(f/'rgb.png')).astype(float) for f in paths]
        for l,(k,a) in enumerate(zip(['Reference','Original','Signed correction','Color fine-tuning'],[ref]+pred)):
            x=26+280*l
            label(d,(x,96),k,20,265,'white')
            place(im,Image.fromarray(a.astype('uint8')),x,132,263,222)
            if l:
                v=scores[l-1]['views'][j]
                label(d,(x,362),f"{v['psnr']:.2f} dB",20,255,'#63e1ca')
                err=abs(a-ref)*4
                pic=np.clip(err,0,255).astype('uint8')
            else:
                label(d,(x,362),'Signed change × 6',18,260,'#ffce7c')
                pic=np.clip(128+(pred[1]-pred[0])*6,0,255).astype('uint8')
            place(im,Image.fromarray(pic),x,404,263,221)
        label(d,(26,646),'Lower left   Correction minus original, centered on gray.    /    Other panels   Absolute error × 4. Darker is better.',17,1110,'white')
        d.rectangle((0,713,(len(frames)+1)*1160/24,720),'#63e1ca')
        if not frames:im.save(p/'comparison.png')
        frames.append(frame(im))
    gif(p/'comparison.gif',frames,400)
for name,items in [('summary',lines),('per_view',per)]:
    with (root/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
    print(name,len(items))

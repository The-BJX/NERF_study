"""Density atlas. Input arrays ordered z,y,x in normalized model coordinates."""
import numpy as np,csv
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from scipy.ndimage import distance_transform_edt
from f_objects import sdf
R=Path('experiments/density')
names=['f_appearance','f_geometry','newcap_v1','lego']
titles=['Appearance object','Geometry assembly','Newcap V1','Lego']
labels=dict(F6='F6 pair',F1='P2',F0='Scratch',F4='F4 geometry',F5='F5 appearance',G1='G1 solid',G2='G2 shell',G3='G3 hybrid',G4='G4 occupancy',G5='G5 calibrated')
def tags(j):
    return (['F6','F5' if j==0 else 'F4'] if j<2 else ['F0','F1','F6','F4'])+['G1','G2','G3','G4','G5']
def volume(j,k): return np.load(R/f'{names[j]}_{k}.npy',mmap_mode='r')
def write(name,rows):
    with (R/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def analyze():
    result=[]; profiles=[]; rays=[]
    for j,name in enumerate(names):
        if j<2:
            axis=3*((np.arange(256)+.5)/256-.5)
            y,x=np.meshgrid(axis,axis,indexing='ij')
            mask=np.stack([sdf(np.stack([x.ravel(),y.ravel(),np.full(x.size,z)],1),name[2:]).reshape(x.shape)<0 for z in axis])
            np.save(R/(name+'_mask.npy'),mask)
            d=distance_transform_edt(~mask).astype('f')-distance_transform_edt(mask).astype('f')
            d-=np.sign(d)*.5
            interior=d< -2
            band=abs(d)<=2
            outside=d>2
            ix=np.clip(np.floor(d).astype(int)+100,0,200).ravel()
            count=np.bincount(ix,minlength=201)
        for k in tags(j):
            v=volume(j,k)
            row=dict(scene=name,method=k,mean=float(v.mean()),peak=float(v.max()),above10=float((v>10).mean()))
            if j<2:
                a,b,c=v[interior],v[band],v[outside]
                row.update(core=a.mean(),median_core=np.median(a),surface=b.mean(),ratio=a.mean()/b.mean(),exterior_share=c.sum()/v.sum(),core_cv=a.std()/a.mean())
                sums=np.bincount(ix,weights=v.ravel(),minlength=201)
                for i in range(1,200):
                    if count[i]: profiles.append(dict(scene=name,method=k,distance=(i-99.5)/256,mean=sums[i]/count[i],n=count[i]))
                print(name,k,*[round(float(row[f]),3) for f in ['core','median_core','surface','ratio','exterior_share']],flush=True)
            result.append(row)
            for z in [96,128,160]:
                for direction in [1,-1]:
                    s=v[z,128,::direction].astype(float)
                    tr=np.exp(-np.r_[0,s.cumsum()[:-1]]/256)
                    alpha=-np.expm1(-s/256)
                    assert np.isclose((tr*alpha).sum(),-np.expm1(-s.sum()/256))
                    for i in range(256):
                        rays.append(dict(scene=name,method=k,z=z,direction=direction,x=direction*((i+.5)/256-.5),sigma=s[i],alpha=alpha[i],T=tr[i],weight=tr[i]*alpha[i]))
    write('metrics',result);write('distance',profiles);write('rays',rays)
if __name__=='__main__': analyze()

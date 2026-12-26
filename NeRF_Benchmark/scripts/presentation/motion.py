"""Build a portable research presentation from saved evidence. CPU only."""
from pathlib import Path as P
from PIL import Image,ImageDraw,ImageFont,ImageOps
from functools import lru_cache
from zipfile import ZipFile,ZIP_DEFLATED
import json,csv,numpy as np,matplotlib as mpl,html
E=P('experiments'); O=E/'presentation'
S=O/'01_slides'; G=O/'02_motion'; A=O/'03_evidence'
for p in (S,G,A):p.mkdir(parents=True,exist_ok=True)
navy='#11283D'; teal='#00796F'; orange='#C8502C'; grey='#526679'; paper='#F5F6F3'; line='#DCE3E1'; white='#FFFFFF'
@lru_cache(None)
def font(size,bold):
    return ImageFont.truetype('segoeuib.ttf' if bold else 'segoeui.ttf',size)
def txt(x,y,s,size=28,color=navy,bold=False,align='la',limit=None):
    s=str(s)
    while limit and font(size,bold).getlength(s)>limit:size-=1
    assert size>=16,(size,s)
    d.text((x,y),s,font=font(size,bold),fill=color,anchor=align)
def box(x,y,w,h,color,r=0):d.rounded_rectangle((x,y,x+w,y+h),r,fill=color)
def pic(path,x,y,w,h):
    a=Image.open(path) if isinstance(path,P) else path
    a=ImageOps.contain(a.convert('RGB'),(w,h),Image.Resampling.LANCZOS)
    im.paste(a,(int(x+(w-a.width)/2),int(y+(h-a.height)/2)))
def start(title,section,sub,foot):
    global im,d
    im=Image.new('RGB',(1600,900),paper);d=ImageDraw.Draw(im)
    box(0,0,1600,10,teal)
    txt(65,36,'SUSTech    /    AI206     •     3D VISION',23,teal,True)
    txt(1535,36,section.upper(),23,grey,True,'ra')
    txt(62,85,title,55,navy,True,limit=1480)
    txt(66,170,sub,30,grey,limit=1460)
    box(65,812,1470,2,line)
    txt(65,836,foot,23,grey,limit=1470)
def strip(images,labels,y=290,h=418):
    width=1470/len(images)
    for i,(a,l) in enumerate(zip(images,labels)):
        x=int(65+i*width)
        txt(x+width/2,y-54,l,30,navy,True,'ma',width-26)
        box(x,y,width-12,h,white,12)
        pic(a,x+6,y+6,int(width)-24,h-12)
def progress(v,label):
    box(65,737,1130,12,line,6);box(65,737,max(12,int(v*1130)),12,teal,6)
    txt(1530,717,label,31,teal,True,'ra')
def rows(f):
    with open(f,encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def read(f):return json.loads(f.read_text())
def freeze(name):
    im.save(S/(name+'.png'));print(name,flush=True)
def animate(name,seq,draw,delay,poster=-1):
    frames=[]
    for i,v in enumerate(seq):
        draw(v,i)
        if i==poster%len(seq):freeze(name)
        frames.append(im.resize((960,540),Image.Resampling.LANCZOS).quantize(256,method=Image.Quantize.FASTOCTREE,dither=Image.Dither.NONE))
    durations=[delay]*len(seq);durations[0]+=550;durations[-1]+=1300
    frames[0].save(G/(name+'.gif'),save_all=True,append_images=frames[1:],duration=durations,loop=0,disposal=2,optimize=False)
    with Image.open(G/(name+'.gif')) as gif:assert gif.n_frames==len(seq)
imgs=P('results/images')
def train(step,i):
    start('How quickly does the object appear?','03   /   Transfer learning','One fixed Newcap validation camera. Each model starts with a fresh spatial grid.','Pilot   •   1,000 updates   /   Seed 206   /   Real saved frames every 50 steps. Playback speed is illustrative.')
    dirs=[E/'track_f'/f'{k}-newcap_v1/snapshots/adaptation' for k in ['F0','F1','F6']]
    cams=[read(p/'camera.json') for p in dirs]
    assert cams[0]==cams[1]==cams[2] and cams[0]['split']=='val'
    ref=P('datasets/processed/newcap')
    f=read(ref/'meta.json')['frames'][cams[0]['index']]
    strip([ref/f['file']]+[p/f'{step:06}.png' for p in dirs],['Reference','From scratch','Chair + Materials','Designed pair'])
    progress(step/1000,f'Step {step:,} / 1,000')
def chair(k,i):
    start('A white background can hide a bad silhouette','01   /   Benchmark','Chair • 3D Gaussian Splatting. Both models are evaluated against the same white background.','Held-out cameras   /   White = opaque in the silhouette panels   /   3,000 updates   /   Mean overlap across all 200 views.')
    a,b=[imgs/('chair-graph-128-3000-206-512'+s)/str(k) for s in ('','-randbg')]
    assert (a/'gt.png').read_bytes()==(b/'gt.png').read_bytes()
    strip([p/(s+'.png') for p in (a,b) for s in ('rgb','alpha')],['White training','Opacity • 0.268 overlap','Random training colors','Opacity • 0.980 overlap'])
    progress((i+1)/50,f'Camera {k} / 399')
def density(z,i):
    start('One shape, three learned interiors','05   /   Density','The plane moves through the object from bottom to top. All three trained fields stay fixed.','Source object   /   256³ voxels   /   Shared log scale for normalized density from 0.01 (black) to 1,000 (yellow).')
    tiles=[]
    for tag in ['mask','F6','G3','G5']:
        a=np.load(E/'density'/f'f_appearance_{tag}.npy',mmap_mode='r')[z,::-1]
        tiles.append(Image.fromarray(a.astype('uint8')*255 if tag=='mask' else mpl.colormaps['inferno']((np.log10(a.clip(.01,1000))+2)/5,bytes=True)[:,:,:3]))
    strip(tiles,['Known solid','Image training','Direct density targets','After calibration'],285,354)
    txt(65,658,'The binary solid marks the boundary. Brighter colors in the other panels mean stronger light absorption.',26,grey)
    progress((z-40)/176,f'Layer {z+1} / 256')
def loss(k,i):
    start('Changing the background loss restores the silhouette','06   /   Recovery','Newcap • the same frozen hybrid decoder and fresh grid initialization. White in the opacity map means opaque.','Fixed validation view   /   Saved milestones at 0, 10, 50, 100, 300, 1,000, 2,000 and 3,000 steps. Unequal time intervals.')
    arr=[np.array(Image.open(E/'g_audit'/f'newcap_v1-G3-{m}'/f'v{k}.png')) for m in ('mse','tau')]
    assert np.array_equal(arr[0][:,:256],arr[1][:,:256])
    strip([Image.fromarray(a) for v in arr for a in np.split(v,4,axis=1)[2:]],['Squared mask error','Opacity','Optical thickness','Opacity'])
    progress(k/3000,f'Step {k:,} / 3,000')
def objects(k,i):
    start('What can two designed objects teach a decoder?','04   /   Synthetic pretraining','One shared decoder learns from two separate spatial grids. The first object emphasizes shape, the second appearance.','Source validation cameras   /   Alternating objects   /   3,000 total updates   /   Matching reference and reconstruction.')
    pics=[]
    for idx,name in enumerate(['f_geometry','f_appearance']):
        f=E/'track_f/F6/snapshots'/f'source_{idx:02}'
        c=read(f/'camera.json'); path=P('datasets/processed')/name
        v=read(path/'meta.json')['frames'][c['index']]
        assert v['id']==c['frame'] and v['split']=='val'
        pics.extend([path/v['file'],f/f'{k:06}.png'])
    strip(pics,['Shape reference','Reconstruction','Material reference','Reconstruction'],300,375)
    progress(k/3000,f'Step {k:,} / 3,000')
if __name__=='__main__':
    animate('04_grid_learning',list(range(50,1001,50)),train,260,5)
    animate('05_source_learning',list(range(50,3001,50)),objects,115)
    animate('08_density_sections',list(range(40,217,4)),density,130,22)
    animate('10_loss_recovery',[0,10,50,100,300,1000,2000,3000],loss,780)
    animate('02_chair_views',list(range(200,400,4)),chair,110,10)

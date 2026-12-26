from density_stats import *
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm
from zipfile import ZipFile,ZIP_DEFLATED
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':'#17314a','axes.titlecolor':'#17314a','pdf.fonttype':42})
def read(key):
    with (R/(key+'.csv')).open() as f:return list(csv.DictReader(f))
pdf=PdfPages(R/'Density.pdf')
page=0
def new(title,sub):
    global page
    page+=1
    f=plt.figure(figsize=(12,8))
    f.text(.05,.94,'AI206    /    NEURAL FIELDS                                      DENSITY STUDY     %02d'%page,color='#167f81',weight='bold')
    f.text(.05,.874,title,fontsize=22,weight='bold')
    f.text(.05,.826,sub,fontsize=11)
    return f
def finish(f,key,foot,bar=False):
    if bar:
        cb=f.colorbar(mpl.cm.ScalarMappable(LogNorm(.01,1000),'inferno'),cax=f.add_axes([.27,.114,.46,.014]),orientation='horizontal')
        cb.ax.tick_params(labelsize=9)
    f.text(.05,.027,foot,fontsize=10)
    f.savefig(R/(key+'.png'),dpi=130)
    pdf.savefig(f,dpi=145);plt.close(f)
def show(ax,a):
    ax.imshow(a,origin='lower',cmap='inferno',norm=LogNorm(.01,1000,clip=True),interpolation='nearest')
    ax.set(xticks=[],yticks=[])
for j in [0,1]:
    f=new(['F6 learned a dense interior. G5 learned a shell.','Thin parts complicate the solid versus shell distinction.'][j],
          titles[j]+'   /   Pretraining grids. Each panel shows a vertical cut through the center, at the same scale.')
    axes=f.subplots(2,4)
    f.subplots_adjust(left=.05,right=.95,top=.765,bottom=.16,wspace=.06,hspace=.21)
    mask=np.load(R/(names[j]+'_mask.npy'))
    for ax,k in zip(axes.flat,['mask',*tags(j)]):
        if k=='mask': ax.imshow(mask[:,128],origin='lower',cmap='gray');ax.set(xticks=[],yticks=[],title='Analytic solid')
        else: show(ax,volume(j,k)[:,128]);ax.set_title(labels[k])
    finish(f,names[j]+'_compare','Normalized density Lσ on a shared logarithmic scale. Black is ≤ 0.01. The binary solid shows the known geometry only.',True)
profiles=read('distance')
colors={'F6':'#143357','G1':'#a58b55','G2':'#007c83','G3':'#9a659e','G5':'#dc5b35'}
f=new('Where does the density peak?','Mean normalized density by signed distance. Negative distances lie inside the analytic solid.')
axes=f.subplots(1,2)
f.subplots_adjust(left=.08,right=.96,top=.72,bottom=.28)
for j,ax in enumerate(axes):
    for tag,color in colors.items():
        arr=np.array([[float(v['distance']),float(v['mean'])] for v in profiles if v['scene']==names[j] and v['method']==tag and int(v['n'])>=100])
        ax.plot(*arr.T,color=color,label=labels[tag],lw=2)
    ax.axvline(0,ls=':',color='black');ax.set(xlim=(-.18,.065),ylim=(0,330),title=titles[j],xlabel='Distance / cube width')
    ax.grid(alpha=.15)
axes[0].set_ylabel('Mean normalized density')
f.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.145),ncol=5)
f.text(.06,.105,'The smooth object’s F6 peak is 70.8 at −0.0176 cube widths. Its core median is 33.25, compared with < 0.001 for G5.')
f.text(.06,.072,'The assembly has fewer deep interior samples. Curves stop where bins contain fewer than 100 voxels.')
finish(f,'distance_plot','Distances use a voxelized Euclidean transform with a half-voxel correction. The profile averages over different surface orientations.')
for j in [2,3]:
    f=new(titles[j]+'   /   The fields after adaptation','Same central vertical section for all models. Full-cube density above 10 is shown under each method name.')
    axes=f.subplots(3,3)
    f.subplots_adjust(left=.05,right=.95,top=.76,bottom=.155,hspace=.32,wspace=.1)
    for ax,k in zip(axes.flat,tags(j)):
        v=volume(j,k);show(ax,v[:,128])
        ax.set_title(f'{labels[k]}   ·   {(v>10).mean():.2%}',fontsize=11,pad=4)
    finish(f,names[j]+'_compare','Threshold 10 describes field concentration, not ground-truth occupancy. G3 remains dense across the cube. G5 recovers spatial structure.',True)
for j,name in enumerate(names):
    f=new(titles[j]+'   /   Three perpendicular cuts','F6, G3 and G5 at the same normalized location. Each plane crosses the center of the model cube.')
    axes=f.subplots(3,3)
    f.subplots_adjust(left=.08,right=.92,top=.75,bottom=.155,hspace=.065,wspace=.05)
    for i,k in enumerate(['F6','G3','G5']):
        v=volume(j,k)
        for l,a in enumerate([v[128],v[:,128],v[:,:,128]]):
            show(axes[i,l],a)
            if not i: axes[i,l].set_title(['Horizontal XY','Frontal XZ','Side YZ'][l])
        axes[i,0].set_ylabel(labels[k],fontsize=11)
    finish(f,name+'_planes','Density Lσ. The nearest voxel center is offset by half a grid interval. Newcap uses the model’s upright orientation.',True)
for j,name in enumerate(names):
    f=new(titles[j]+'   /   What can each side see?','F6 centerline along X. Blue travels left to right, orange travels right to left. The density itself is identical.')
    axes=f.subplots(3,1,sharex=True)
    f.subplots_adjust(left=.115,right=.95,top=.77,bottom=.16,hspace=.18)
    s=volume(j,'F6')[128,128].astype(float)
    x=(np.arange(256)+.5)/256-.5
    axes[0].fill_between(x,s,color='#425772')
    for sign,color in [(1,'#007c91'),(-1,'#dd6829')]:
        q=s[::sign]/256
        tr=np.exp(-np.r_[0,q.cumsum()[:-1]])
        axes[1].plot(x[::sign],tr,color=color,lw=2)
        axes[2].plot(x[::sign],-tr*np.expm1(-q),color=color,lw=2)
    for ax,label in zip(axes,['Density Lσ','Transmittance','Weight']):
        ax.set_ylabel(label);ax.grid(alpha=.16);ax.set_xlim(-.5,.5)
    axes[2].set_xlabel('X / cube width, relative to center')
    finish(f,name+'_ray','Weight = incoming transmittance × local opacity. These are diagnostic lines through the cube, independent of any camera pose.')
f=new('How to read the measurements','32 saved fields   /   256³ voxel centers per field   /   inference only   /   target seed 206, step 3,000')
for i,(head,body) in enumerate([
('What was restored','F checkpoints use the final shared decoder and the matching per-object grid bank. G checkpoints use their saved\nsource grids. Target fields use the complete adapted grid and decoder. F1 is P2. F0 is scratch.'),
('Spatial scale','L is the longest bounding-box side. The model evaluates σ at each cube center sample. Multiplying by L makes\ndensity comparable per cube width. One voxel has local opacity 1 − exp(−Lσ / 256).'),
('Known source shapes','Core and exterior exclude a ±2-voxel boundary band. The appearance object has F6 mean core density 41.44\nand band mean 31.97. G5 gives 2.94 and 79.49. The band includes both inside and outside voxels.'),
('What cannot be inferred','Density measures light extinction. A filled interior need not represent physical material. Real targets do not have\nknown internal geometry. Central rays and selected fields cannot establish a universal ideal density profile.'),
('Reproduction','From NeRF_Benchmark run density_extract.py, density_stats.py, density_sheets.py and density_report.py in\nscripts with the core interpreter. Each volume has a source checkpoint hash and coordinate transform.')]):
    y=.735-i*.14
    f.text(.055,y,head,weight='bold',fontsize=14,color='#167f81')
    f.text(.055,y-.068,body,fontsize=11,linespacing=1.45)
finish(f,'notes','AI206   /   Track F and G checkpoint analysis')
pdf.close()
with ZipFile(R/'Atlas.zip','w',ZIP_DEFLATED) as z:
    for p in R.iterdir():
        if p.suffix in ['.gif','.png','.csv','.json','.pdf']: z.write(p,p.name)
    for p in Path('scripts').glob('density_*.py'): z.write(p,'scripts/'+p.name)

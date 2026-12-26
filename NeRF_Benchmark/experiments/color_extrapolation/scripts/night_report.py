import csv,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
p=Path(__file__).resolve().parents[1]/'overnight'
a=list(csv.DictReader(open(p/'table.csv')))
s=list(csv.DictReader(open(p/'sensitivity.csv')))
D={(x['split'],x['case'],int(x['seed']),int(x['steps'])):x for x in a}
S={(x['split'],x['case'],int(x['steps'])):x for x in s}
splits=['newcap_v1','newcap_v2','lego_high','newcap','pos3b','lego']
names=['Newcap low to high','Newcap high to low','Lego low to high','Newcap mixed','Pos3b','Lego standard']
fig=plt.figure(figsize=(8.5,11))
ink='#12314a';blue='#146d77';rust='#b44d29'
def text(y,msg,size=10,c=ink,b=False):
 fig.text(.085,y,msg,fontsize=size,color=c,va='top',weight='bold' if b else 'normal',linespacing=1.4)
text(.953,'AI206    /    SUSTech      •      NEURAL RENDERING     /     20 DEC 2026',9,blue,True)
text(.914,'Can direction jitter help unseen views?',22,ink,True)
text(.862,'On the real turntable, small changes to the color input during training helped the model\nrender the object from the other elevation. The effect was much smaller on synthetic Lego.',11)
text(.802,'01    Foreground PSNR change from adding direction jitter',13,ink,True)
text(.771,'Dots show paired seeds at 3,000 steps. Bars show their mean. Positive values favor jitter.',9)
ax=fig.add_axes([.30,.56,.605,.182])
for i,split in enumerate(splits):
 z=[seed for seed in [206,207,208] if all((split,v,seed,3000) in D for v in ['M1','H1'])]
 delta=[float(D[split,'H1',k,3000]['fg_psnr'])-float(D[split,'M1',k,3000]['fg_psnr']) for k in z]
 print(split,len(z),round(np.mean(delta),3))
 ax.barh(i,np.mean(delta),color=blue if np.mean(delta)>0 else rust,height=.52,alpha=.67)
 ax.scatter(delta,[i]*len(z),s=18,color=ink)
 ax.text(max(delta+[0])+.12,i,f'{np.mean(delta):+.2f}',va='center',fontsize=9)
ax.set_yticks(range(6),names,fontsize=9);ax.invert_yaxis();ax.set_xlim(-1,5.6)
ax.axvline(0,color=ink,lw=.75);ax.spines[:].set_visible(False);ax.set_xlabel('Change in dB')
text(.487,'02    Sensitivity at fixed points on Newcap',13,ink,True)
text(.458,'At 12,000 steps, the original model’s density varied with viewing direction. Spatial density\nremoved that variation. Adding jitter also reduced RGB variation across a 0–80° sweep.',10)
ax=fig.add_axes([.08,.276,.84,.128]);ax.axis('off')
rows=[]
for split in splits[:2]:
 for case,title in zip(['A1','M1','H1'],['Original','Spatial + mask','Spatial + mask + jitter']):
  r=D[split,case,206,12000];q=S[split,case,12000]
  rows.append([names[splits.index(split)],title,*[f'{float(v):.3f}' for v in [r['fg_psnr'],r['iou'],q['rgb_std'],q['density_cv']]]])
tab=ax.table(cellText=rows,colLabels=['Split','Training','FG dB','IoU','RGB SD','Density CV'],colWidths=[.22,.29,.11,.10,.13,.15],cellLoc='center',bbox=(0,0,1,1))
tab.auto_set_font_size(False);tab.set_fontsize(8.5)
for (i,j),cell in tab.get_celld().items():
 cell.set_edgecolor('white');cell.set_facecolor(ink if not i else '#d8eeee' if i%3==0 else '#f0f4f6');cell.get_text().set_color('white' if not i else ink)
text(.26,'Seed 206. RGB SD is mean channel standard deviation. Density CV is the median coefficient of variation.\nPoints were sampled using expected depth from the original 3,000-step model on training views.',8.5)
text(.204,'03    What the comparison isolates',13,ink,True)
text(.174,'Both models in the graph use direction-independent density, a random background per batch\nand a mask loss. Only the jitter model perturbs color elevation uniformly within ±15° per batch.\nPhysical rays stay fixed. Evaluation uses unperturbed directions and white backgrounds.',10)
text(.097,'Exploratory results on previously examined splits. The two real directions share a single capture.\nHigher silhouette IoU does not establish physical surface accuracy. Replicate on a new object before\ngeneralizing. All fits use the BJX PyTorch hash grid at 128 pixels wide.',9,blue)
fig.savefig(p/'research.pdf');fig.savefig(p/'research.png',dpi=100)

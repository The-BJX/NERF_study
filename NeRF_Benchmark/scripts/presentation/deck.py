"""Make the static comparisons, portable slide player and PDF from local records."""
import motion as m
from motion import start,txt,box,strip,pic,freeze,rows,read,navy,teal,orange,grey,line,paper,white,E,S,O,A,G,P,np,Image,imgs
import shutil,html,json,csv,zipfile
paths=['results/all_runs.csv','experiments/random_bg/comparisons/pilot.csv','experiments/row_bias/paired.csv','experiments/color_extrapolation/overnight/means.csv','experiments/color_extrapolation/occlusion_phase2/paired.csv','experiments/transfer/trackA.csv','experiments/transfer/BC.csv','experiments/track_d/summary.csv','experiments/track_e/1000/retention.csv','experiments/track_f2/summary.csv','experiments/track_g1/comparison.csv','experiments/density/metrics.csv','experiments/g_audit/tests.csv','experiments/g_audit/clipped.csv','experiments/track_g2/comparison.csv']
for i,p in enumerate(paths):shutil.copyfile(p,A/(f'{i:02}_'+p.replace('/','-')))
def table(i):return rows(paths[i])
def mean(i,key,**kw):
    values=[float(r[key]) for r in table(i) if all(r[k]==v for k,v in kw.items())]
    assert values and np.isfinite(values).all(),kw
    return np.mean(values)
def bars(title,section,sub,foot,labels,columns,colors,out):
    start(title,section,sub,foot)
    w=1090/len(columns)
    step=474/len(labels)
    for j,(name,values,maximum,digits) in enumerate(columns):
        x=437+j*w
        txt(x,249,name,26,teal,True,limit=w-20)
        for i,(label,v) in enumerate(zip(labels,values,strict=True)):
            y=321+i*step
            if j==0:txt(65,y,label,26,navy,True,limit=350)
            box(x,y+7,w-105,19,line,7)
            box(x,y+7,max(2,(w-105)*v/maximum),19,colors[i],7)
            txt(x+w-21,y-1,f'{v:.{digits}f}',26,navy,True,'ra')
    freeze(out)
start('What does a neural renderer learn?','Research overview','From convincing images to reliable silhouettes and faster adaptation to new objects.','SUSTech   /   AI206   •   Local experiments on an RTX 5060   /   Reduced resolution, 128 pixels wide')
strip([imgs/'chair-graph-128-3000-206-512/200/rgb.png',imgs/'chair-graph-128-3000-206-512/200/alpha.png',imgs/'chair-graph-128-3000-206-512-randbg/200/alpha.png'],['Rendered image','Learned opacity','After background changes'],292,420)
txt(800,742,'Can an image look right when the model gets the background wrong?',31,teal,True,'ma')
freeze('00_opening')
methods=['classic','hash','nv','ku','tu','nu','ru','graph']
def bench(k):return [mean(0,k,group='pilot',split='chair',method=v) for v in methods]
bars('The best image score hid the worst silhouette','01   /   Benchmark','Chair • Peak signal-to-noise ratio (PSNR) measures pixel accuracy. Silhouette overlap measures mask agreement.','3,000 updates per reduced pilot. Training costs differed. Published scores are excluded. Higher is better in both columns.',
['Classical NeRF','Instant-NGP · PyTorch','Instant-NGP · official','K-Planes','Tri-MipRF','NeuRBF','Rip-NeRF','3D Gaussian Splatting'],[('Image PSNR · dB',bench('psnr'),36,2),('Silhouette overlap · 0 to 1',bench('iou'),1,3)],[grey,grey,teal,grey,grey,grey,grey,orange],'01_benchmark')
start('Changing the color direction helped unfamiliar views','02   /   Extrapolation','During training, the color decoder sees a random elevation shift of up to 15°. The camera rays stay fixed.','Foreground PSNR change at 3,000 updates. Three paired seeds. The two elevation shifts use the same real object.')
txt(65,255,'Test setting',26,grey,True);txt(560,255,'Change in foreground PSNR (dB)',26,grey,True)
for i,(v,l) in enumerate(zip(['newcap_v1','newcap_v2','lego_high','lego','newcap','pos3b'],['Newcap · low to high','Newcap · high to low','Lego · high views','Lego · standard','Newcap · mixed views','Figurine · standard'])):
    a,b=[mean(3,'fg_psnr',split=v,case=c,steps='3000') for c in ['H1','M1']]
    delta=a-b;y=327+i*72
    txt(65,y,l,29,navy,True);box(670,y-8,2,56,grey)
    box(670+min(0,delta*176),y+6,abs(delta)*176,26,teal if delta>0 else orange,6)
    txt(1500,y,f'{delta:+.2f}',30,navy,True,'ra')
freeze('03_direction')
labels=['From scratch','Chair + Materials','Chair alone','Materials alone','Designed shape alone','Designed material alone','Designed pair','Drums + Ficus']
cols=[]
for name,s in zip(['Newcap V1','Lego','Hotdog'],['newcap_v1','lego','hotdog']):
    vals=[mean(9,'fg_psnr',target=s,variant='F'+str(i)) for i in range(8)]
    cols.append((name,vals,24,2))
bars('The designed pair led on Lego and Hotdog','04   /   Synthetic pretraining','Foreground PSNR in decibels after 3,000 adaptation steps. Chair + Materials led on Newcap.','Means over three adaptation seeds. Source checkpoints were fixed. No comparison with 10 or 20 source objects was run.',labels,cols,[grey,navy,grey,grey,orange,grey,teal,grey],'06_pair')
start('Direct 3D supervision cut pretraining time','05   /   Density','Each point receives a density target. Surface points also receive color targets. What happens on a new object?','Optimization times from separate sessions. Direct runs kept grids on the GPU. Shared point preparation took another 2.32 seconds.')
for i,(k,title,caption) in enumerate([('F6','Image training','3,000 rendering updates'),('G3','Direct training','3,000 spatial updates'),('G5','Direct + calibration','300 extra rendering updates')]):
    x=65+495*i; col=[navy,orange,teal][i]
    box(x,255,475,473,white,20);txt(x+24,281,title,33,col,True)
    txt(x+24,345,f"{mean(10,'pre',tag=k):.1f} s",62,col,True)
    txt(x+24,438,caption,25,grey)
    box(x+24,518,425,2,line)
    txt(x+24,548,'Mean test PSNR after adaptation',24,grey)
    txt(x+24,600,f"{mean(14,'psnr',variant=k):.2f} dB",48,navy,True)
txt(65,750,'The fastest decoder failed on both targets with the original mask loss.',29,orange,True)
freeze('07_cost')
start('The renderer queried space outside the training cube','06   /   Diagnosis','The same source decoder and spatial grid, before and after excluding density outside the supervised region.','Hybrid density model   /   Four held-out views per synthetic object   /   Only the rendering domain changes.')
for j,(s,l) in enumerate([('f_geometry','Shape object'),('f_appearance','Material object')]):
    x=65+j*750
    txt(x,240,l,30,navy,True)
    a=mean(12,'iou',scene=s,tag='G3',mode='original',samples='32')
    b=mean(13,'iou',scene=s,tag='G3',mode='original')
    for i,(sub,v) in enumerate([('',a),('clipped',b)]):
        img=Image.open(E/'g_audit'/f'{s}-G3-original'/sub/'test32.png').crop((256,0,512,128))
        pic(img,x,302+i*233,425,212)
        txt(x+447,340+i*233,['Original','Cube only'][i],27,grey)
        txt(x+447,386+i*233,f'{v:.3f}',45,[orange,teal][i],True)
        txt(x+447,452+i*233,'silhouette overlap',23,grey)
freeze('09_domain')
keys=['G3','D','I','T','DI','DT','IT','DIT','G5T','F6T']
lab=['Direct baseline','Cube only','Fresh-grid penalty','Thickness loss','Cube + fresh grid','Cube + thickness','Fresh grid + thickness','All three changes','Calibrated + thickness','Image training + thickness']
bars('The three changes did not add up','06   /   Controlled comparison','Mean over Newcap V1 and Lego. The thickness loss penalizes density along known background rays.','3,000 steps   /   Seed 206   /   The two bottom rows are reference models. Background opacity and overlap are geometry proxies.',lab,
[(n,[mean(14,k,variant=v) for v in keys],m,d) for n,k,m,d in [('PSNR · dB ↑','psnr',23,2),('Overlap ↑','iou',1,3),('Perceptual error ↓','lpips',.8,3)]],[orange,orange,grey,teal,grey,grey,grey,grey,teal,navy],'11_changes')
start('Calibration recovers most of the image quality','06   /   Trade-off','The shared image-trained decoder remains the strongest reference. The calibrated model is cheaper to pretrain.','Two targets, one seed. Timings exclude preparation and evaluation. Perceptual error uses VGG features. Lower is better.')
for i,(key,title) in enumerate([('F6T','Image training'),('G5T','Direct + calibration'),('T','Direct training')]):
    x=65+495*i;col=[navy,teal,grey][i]
    box(x,248,473,429,white,18)
    txt(x+25,277,title,32,col,True)
    txt(x+25,344,f"{mean(14,'psnr',variant=key):.2f} dB",52,col,True)
    txt(x+25,425,'Mean held-out image PSNR',24,grey)
    for j,(label,value) in enumerate([('Pretraining',f"{mean(10,'pre',tag=['F6','G5','G3'][i]):.1f} s"),('Perceptual error',f"{mean(14,'lpips',variant=key):.3f}"),('Silhouette overlap',f"{mean(14,'iou',variant=key):.3f}")]):
        txt(x+25,493+j*48,label,25,grey);txt(x+442,493+j*48,value,26,navy,True,'ra')
txt(65,719,'All three use the thickness loss. The next check is whether the trade-off holds on new physical objects.',29,teal,True,limit=1450)
freeze('12_close')
start('What else did we test?','Appendix   /   Negative and mixed results','These checks informed the main comparison. Their measurements use different tasks and should be read separately.','Details and source tables are indexed in the research guide. Agreement across views is a proxy for geometry.')
for i,(title,line1,line2) in enumerate([
('Pixel weighting','63 paired comparisons','Changing image-row weights gave mixed results.'),
('Occlusion','54 alternative fits','Revealing hidden samples gave no consistent gain.'),
('Hidden density','Newcap at 3,000 steps','Attenuating hidden density reduced foreground accuracy.'),
('Decoder adaptation','195 recorded fits','Residual corrections gave small, inconsistent gains.'),
('Continual learning','45 recorded fits','Replay reduced forgetting. Forward transfer was uncertain.')]):
    y=265+i*104;box(65,y,1470,90,white,10)
    txt(85,y+23,title,27,teal,True);txt(435,y+25,line1,25,grey);txt(795,y+25,line2,25,navy,limit=715)
freeze('13_other_tests')
bars('Replay helped the decoder remember earlier objects','Appendix   /   Continual learning','Drop in foreground PSNR when using the latest shared decoder on older grids. Smaller losses are better.','1,000 steps per object. Paths share captures and source objects. Retention does not measure how quickly a new object learns.',
['Inherit all updates','Replay old features','Replay + validation gate'],[('Mean loss · dB',[-mean(8,'vs_snapshot',method=str(i)) for i in [2,3,4]],3,3),('Worst loss · dB',[-min(float(r['vs_snapshot']) for r in table(8) if r['method']==str(i)) for i in [2,3,4]],4,3)],[orange,teal,navy],'14_retention')

start('Pretraining helped most in the first few hundred updates','04   /   Adaptation speed','Validation image PSNR in decibels. The horizontal axis uses logarithmic spacing to show the early steps.','Three adaptation seeds per scene   /   3,000-step runs   /   Validation camera distributions differ from the held-out tests.')
for j,(scene,title) in enumerate(zip(['newcap_v1','lego','hotdog'],['Newcap V1','Lego','Hotdog'])):
    x0=115+490*j;w=391
    txt(x0+w/2,245,title,30,navy,True,'ma')
    def loc(s,v):return x0+w*np.log(s/50)/np.log(60),670-(v-8)*21
    for tick in [10,15,20,25]:
        _,y=loc(50,tick);box(x0,y,w,2,line);txt(x0-12,y-15,tick,21,grey,False,'ra')
    for tick in [50,100,300,1000,3000]:
        x,_=loc(tick,10);txt(x,675,tick,21,grey,False,'ma')
    for k,(variant,color,label) in enumerate([('F0',orange,'From scratch'),('F1',navy,'Chair + Materials'),('F6',teal,'Designed pair')]):
        points=[loc(s,mean(9,'val'+str(s),target=scene,variant=variant)) for s in (50,100,300,1000,2000,3000)]
        m.d.line(points,fill=color,width=5)
        for x,y in points:m.d.ellipse((x-6,y-6,x+6,y+6),fill=color)
        if not j:
            box(250+k*400,760,41,6,color);txt(307+k*400,745,label,26,color,True)
freeze('06_speed')

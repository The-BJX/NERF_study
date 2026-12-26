"""Build a file:// gallery. Large resources are loaded only on selection."""
from show_charts import *
from html import escape
import os,zipfile,shutil,sys
from collections import Counter
def relative(p):return P(os.path.relpath(p,R)).as_posix()
def entry(section,k,kind,p,src=''):
    with Image.open(p) as im:n=im.n_frames
    return [section,k,kind,n,relative(p),relative(src) if src else '']
def catalog():
    result=[]
    for f in ['archive','traces','diagnostics']:
        with (R/(f+'.csv')).open() as fh:
            for sec,k,t,n,d,s in csv.reader(fh):
                assert P(s).exists(),s
                result.append([sec,k,t,int(n),'gallery/'+d,relative(s)])
    for p in list((R/'continual').glob('*'))+list(P('results/images').glob('showcase_*')):
        if p.parent.name=='images' and not (R/p.name.removeprefix('showcase_')/'result.json').exists():continue
        if p.parent.name=='continual' and len(list(p.glob('*/error.png')))!=16:continue
        sec,k,t,n,d,s=sweep(p)
        result.append([sec,k,t,n,'gallery/'+d,relative(s)])
    for f in (E/'density').glob('*.gif'):result.append(entry('08 Direct supervision',f.stem,'Spatial sweep',f))
    for f in (E/'presentation/02_motion').glob('*.gif'):result.append(entry('12 Prior highlights',f.stem,'Prior presentation',f))
    for row in result:
        assert (R/row[4]).exists(),row
    return sorted(result)
def highlights():
    out=[]
    for scene in scenes:
        for tags,title,slug,_ in groups:
            p=H/(scene+'_'+slug+'.gif')
            if p.exists():out.append(entry('01 Side by side',scenes[scene]+' · '+title,'Training frames',p))
    for tag,title in names.items():
        for scene in scenes:
            p=H/(scene+'_run_'+tag+'.gif')
            if p.exists():out.append(entry('02 Individual runs',scenes[scene]+' · '+title,'Training frames',p))
    with (R/'pairs.csv').open() as fp:
        for row in csv.DictReader(fp):
            out.append(entry('05 Matched test views',row['title'],'Matched cameras',H/row['file']))
    for p in sorted(H.glob('source_*.gif')):
        out.append(entry('03 Source learning',{'source_G1':'Solid interior','source_G2':'Surface shell','source_G3':'Shell and interior','source_G4':'Occupancy','source_G5':'Rendering calibration','source_P2':'Chair and Materials','source_F6':'Designed pair'}[p.stem],'Training frames',p))
    for p in sorted(C.glob('*.png')):
        out.append(entry('04 Charts',p.stem.replace('_',' '),'Chart',p))
    return out
def page(data,compact):
    links=''.join(f'<a href="{escape(url)}">{escape(label)}</a> ' for label,url in [('Test results','test.csv'),('Paired changes','differences.csv'),('Validation history','validation.csv'),('Per camera','per_camera.csv'),('Reading guide','Guide.txt')])
    if not compact:links+=' <a href="catalog.csv">Full index</a>'
    src=' '.join(f'<a href="tables/{i:02}_{p.name}">{files[i]}</a>' for i,p in enumerate(paths))
    return """<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Learning to see an object</title>
<style>
*{box-sizing:border-box}body{background:#101f33;color:#f3f7fa;font:16px/1.5 Segoe UI,sans-serif;margin:2vh 3vw}
a{color:#78e4d0;margin-right:14px}header,.bar{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
header{justify-content:space-between}h1{font-size:clamp(18px,2.5vw,30px);margin:0}
select,input,button{background:#213750;color:white;border:1px solid #587591;padding:8px;border-radius:5px;font:inherit;max-width:100%}
button{cursor:pointer}button:hover{background:#087069}main{display:grid;grid-template-columns:minmax(230px,26%) 1fr;gap:18px;margin:14px 0}
aside{overflow:auto;height:72vh}aside button{display:block;text-align:left;width:100%;margin:0 0 6px;overflow-wrap:anywhere;font-size:14px}
small{color:#87ded3;display:block}button.on{border-color:#63e1ca;background:#195452}section{text-align:center;min-width:0}
img{width:100%;height:66vh;object-fit:contain}#desc{overflow-wrap:anywhere;font-size:14px}p,details{color:#bbcfdf;font-size:14px}summary{cursor:pointer}
@media(max-width:780px){main{display:flex;flex-direction:column-reverse}img{height:44vh}aside{height:34vh}}
</style><header><h1>Learning to see an object</h1><div>""" +links+"""</div></header>
<p>Training frames follow one camera through real updates. Camera sweeps change the view at a fixed checkpoint. Spatial sweeps move through a volume. Select a clip to restart it, or click the picture for full size.</p>
<div class=bar><select id=sec aria-label=Study></select><select id=typ aria-label=Media></select><input id=q placeholder="Scene, run ID or method"><button id=prev>← Back</button><button id=next>Next →</button><span id=count></span></div>
<main><aside id=list></aside><section><a id=full target=_blank><img id=pic alt="Selected research figure"></a><div id=desc></div></section></main>
<details><summary>Study tables and definitions</summary><p>""" +src+"""</p><p>Foreground quality uses peak signal-to-noise ratio in decibels. Higher is better. Overlap is mask intersection divided by union. Lower perceptual error is better. Scores on validation frames are separate from full test means.</p></details>
<script>
const data="""+json.dumps(data)+""";
const el=id=>document.getElementById(id),sec=el('sec'),typ=el('typ'),q=el('q'),list=el('list'),pic=el('pic')
for(const [menu,j,title] of [[sec,0,'All studies'],[typ,2,'All media']]){
menu.add(new Option(title,''));for(const x of new Set(data.map(r=>r[j])))menu.add(new Option(x,x))}
let matches=[],pos=0
function show(i){
if(!matches.length){pic.removeAttribute('src');el('full').removeAttribute('href');el('desc').textContent='No matching records';el('count').textContent='0';return}
pos=(i+matches.length)%matches.length;let [s,k,t,n,path,src]=matches[pos]
pic.src=path;el('full').href=path;pic.alt=k
el('count').textContent=(pos+1)+' / '+matches.length
el('desc').textContent=s+' · '+k+' · '+n+' frame'+(n===1?'':'s')+'  '
if(src){const a=document.createElement('a');a.href=src;a.textContent='Source';el('desc').append(a)}
list.querySelector('.on')?.classList.remove('on');list.children[pos].classList.add('on');list.children[pos].scrollIntoView({block:'nearest'})}
function filter(){matches=data.filter(r=>(!sec.value||sec.value===r[0])&&(!typ.value||typ.value===r[2])&&q.value.toLowerCase().split(' ').every(w=>r.join(' ').toLowerCase().includes(w)))
list.replaceChildren();matches.forEach(([s,k,t],i)=>{let b=document.createElement('button'),c=document.createElement('small');c.textContent=t;b.append(c,k);b.onclick=()=>show(i);list.append(b)});show(0)}
sec.onchange=typ.onchange=q.oninput=filter;el('prev').onclick=()=>show(pos-1);el('next').onclick=()=>show(pos+1);filter()
</script></html>"""
if __name__=='__main__':
    a=highlights();data=a+catalog()
    with (R/'catalog.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['study','run','type','frames','media','source']);w.writerows(data)
    (R/'tables').mkdir(exist_ok=True)
    for i,p in enumerate(paths):shutil.copyfile(p,R/'tables'/f'{i:02}_{p.name}')
    for small in [True,False]:
        (R/('Present.html' if small else 'index.html')).write_text(page(a if small else data,small),encoding='utf8')
    print(Counter(row[2] for row in data))
    if '--package' in sys.argv:
        with zipfile.ZipFile(R/'Presentation.zip','w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for p in [R/f for f in ['Present.html','pairs.csv','differences.csv','verification.csv','Guide.txt','test.csv','validation.csv','per_camera.csv']]+list((R/'tables').glob('*.csv'))+list(C.glob('*.png'))+list(H.glob('*.*')):
                z.write(p,p.relative_to(R))
        with zipfile.ZipFile(R/'Presentation.zip') as z:assert z.testzip() is None

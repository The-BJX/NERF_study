"""Package a self-contained local web deck. No network or model execution."""
from motion import *
import base64,re,zipfile
notes=[
'Ask which pixels belong to the chair. The middle panel reveals a nearly opaque background despite a convincing white render.',
'Compare the last row with official Instant-NGP. Both image scores are high, but the silhouettes differ sharply. All are reduced local runs. Equal updates do not mean equal cost.',
'Watch the background as the held-out camera moves. Randomizing the training background makes a false opaque background costly. The overlap scores are averages over 200 cameras.',
'Changing the direction given to the color network helped when the camera elevation changed. The same intervention did little on mixed views. These two large gains come from one real object.',
'Follow the same validation camera across three separate runs. The grid stores spatial detail. The decoder turns grid features into color and density. Only the pretrained decoder is carried over.',
'Each object has its own grid. They share one decoder. The left assembly supplies thin structures and holes, while the smooth object supplies varied textures and highlights.',
'The designed pair wins on the two synthetic targets. Chair and Materials still lead on the real figurine. This experiment does not establish equivalence to a larger source collection.',
'Read these curves as validation scores. The gaps are largest early in training. The three-seed average measures adaptation variation, with fixed pretrained decoders.',
'Direct training uses known geometry and appearance. Its time advantage includes different grid handling. Calibration adds 300 image-rendering updates on the two synthetic sources.',
'The moving plane is spatial. The checkpoint stays fixed. Compare the irregular interior with the thin shell after calibration. Photographs constrain visible surfaces more than hidden interiors.',
'Each thumbnail contains RGB on the left and opacity on the right. Excluding queries outside the supervised cube helps on the source. It cannot by itself repair a fresh grid.',
'When optical thickness is large, opacity approaches one and its derivative approaches zero. Penalizing thickness directly restores a gradient on reliable background rays.',
'The fresh-grid penalty encourages small initial density. Cube restriction and the penalty both address specific problems. Combining every change did not give the highest final score.',
'Close here for a short talk. Calibration with the thickness loss used about 58 percent less recorded optimization time than image training. The remaining quality gap matters, especially for perceptual error.',
'Optional discussion. Negative results shaped the next experiments. Occlusion can suppress individual gradients without explaining most novel-view error.',
'Optional discussion. Replay stores a small set of earlier feature and output pairs. This reduced forgetting, while benefits on unfamiliar objects remained uncertain.']
slides=sorted(S.glob('*.png'))
assert len(slides)==len(notes)
pages=[];poster=Image.new('RGB',(1600,900))
pdf=[]
for i,p in enumerate(slides):
    image=Image.open(p).convert('RGB')
    assert image.size==(1600,900)
    pdf.append(image);poster.paste(image.resize((400,225),Image.Resampling.LANCZOS),(400*(i%4),225*(i//4)))
    g=G/(p.stem+'.gif')
    def src(f):return 'data:image/'+f.suffix[1:]+';base64,'+base64.b64encode(f.read_bytes()).decode()
    pages.append(dict(p=src(p),g=src(g) if g.exists() else '',label=p.stem.split('_',1)[1].replace('_',' '),note=notes[i]))
poster.save(O/'overview.jpg',quality=94)
pdf[0].save(O/'AI206.pdf',save_all=True,append_images=pdf[1:],resolution=120,quality=96,subsampling=0)
(O/'Notes.md').write_text('# Presenter notes\n\nUse slides 1–14 for the main talk. Slides 15–16 are optional. Arrow keys advance, M toggles motion, R replays, N shows notes and F enters full screen. The PDF uses still frames.\n\n'+'\n\n'.join('## '+str(i+1)+' · '+v['label'].title()+'\n\n'+v['note'] for i,v in enumerate(pages)),encoding='utf8')
page="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>AI206 | What does a neural renderer learn?</title>
<style>*{box-sizing:border-box}body{margin:0;background:#0b1c29;color:white;font:16px system-ui;display:flex;height:100dvh;flex-direction:column}main{flex:1;min-height:0}img{object-fit:contain;width:100%;height:100%}footer{display:flex;gap:12px;align-items:center;justify-content:center;flex-wrap:wrap;padding:9px}button{background:#1d394d;border:0;color:white;padding:8px 13px;border-radius:7px;font:inherit;cursor:pointer}button:hover{background:#00796f}aside{background:#18364a;padding:1em 8%;line-height:1.5}span{color:#80e4d3}</style>
<main><img id=slide></main><aside hidden id=note></aside><footer><button onclick="go(-1)">← Back</button><span id=count></span><button onclick="go(1)">Next →</button><button id=motion onclick="toggle()"></button><button onclick="replay()">Replay</button><button onclick="notes()">Notes</button><button onclick="full()">Full screen</button></footer>
<script>const pages=DATA;let i=0,play=!matchMedia('(prefers-reduced-motion: reduce)').matches;
function go(k){i=Math.min(pages.length-1,Math.max(0,i+k));const v=pages[i];slide.src=play&&v.g?v.g:v.p;slide.alt=v.label;count.textContent=(i+1)+' / '+pages.length+(v.g?' • GIF':'');motion.textContent=play?'Use stills':'Use motion';note.textContent=v.note}
function notes(){note.hidden=!note.hidden}function toggle(){play=!play;go(0)}
function replay(){if(!pages[i].g)return; play=true;slide.src=pages[i].p;setTimeout(()=>{go(0);slide.src=pages[i].g+'#'+Date.now()},60)}
function full(){if(document.fullscreenElement)document.exitFullscreen();else document.documentElement.requestFullscreen()}
document.onkeydown=e=>{let f={ArrowLeft:()=>go(-1),ArrowRight:()=>go(1),' ':()=>go(1),Home:()=>go(-99),End:()=>go(99),n:notes,m:toggle,f:full,r:replay}[e.key];if(f){e.preventDefault();f()}};slide.onclick=()=>go(1);go(0)</script></html>"""
(O/'Present.html').write_text(page.replace('DATA',json.dumps(pages)),encoding='utf8')
assert sum(bool(p['g']) for p in pages)==5
for link in re.findall(r'\]\(([^)]+)\)',P('RESEARCH.md').read_text(encoding='utf8')):assert P(link).exists(),link
with ZipFile(O/'AI206_bundle.zip','w',ZIP_DEFLATED) as z:
    for f in [*slides,*G.glob('*.gif'),*A.glob('*.csv'),O/'Present.html',O/'AI206.pdf',O/'Notes.md',O/'overview.jpg']:
        z.write(f,f.relative_to(O))
with ZipFile(O/'AI206_bundle.zip') as z:assert z.testzip() is None
print(len(pages),'pages verified')
# Keep phase navigation independent of the paths embedded in run manifests.
phase_data=[
('01_benchmark',[0,1,2],'run.py prepare.py score.py random_bg.py check_projection.py'),
('02_elevation',[3,13],'compare_row_bias.py elevation_loss.py transfer/density.py'),
('03_transfer',[4,14],'run_bc.py run_d.py continual.py transfer/learning.py'),
('04_synthetic',[5,6],'f_objects.py run_f.py run_f2.py finish_f2.py analyze_f2.py'),
('05_density',[7,8],'run_g.py probe_g.py density_extract.py density_stats.py density_sheets.py density_report.py'),
('06_recovery',[9,10,11,12],'g_source.py g_reset.py g_clip.py g_support.py run_g2.py eval_g2.py report_g2.py')]
text=P('RESEARCH.md').read_text(encoding='utf8')
sections=text.split('\n## ')[1:7]
index=['# Research phases','[Full guide](../RESEARCH.md) · [Local presentation](../experiments/presentation/Present.html)']
for (folder,nums,code),body in zip(phase_data,sections,strict=True):
    dst=P('research')/folder
    dst.mkdir(parents=True,exist_ok=True)
    index.append(f'[{body.splitlines()[0]}]({folder}/README.md)')
    parts=['# '+body.strip().replace('](','](../../'),'## Presentation material']
    for n in nums:
        for f in slides:
            if f.name.startswith(f'{n:02}_'):
                gif=G/(f.stem+'.gif')
                parts.append(f'[{f.stem[3:].replace("_"," ").title()}](../../{f.as_posix()})'+(f' · [Animation](../../{gif.as_posix()})' if gif.exists() else ''))
    parts.extend(['## Implementation',' · '.join(f'[{s}](../../scripts/{s})' for s in code.split())])
    if folder.startswith('02'):parts.append('[Elevation and occlusion scripts](../../experiments/color_extrapolation/scripts/)')
    parts.append('[All phases](../README.md)')
    (dst/'README.md').write_text('\n\n'.join(parts)+'\n',encoding='utf8')
P('research/README.md').write_text('\n\n'.join(index)+'\n',encoding='utf8')
for file in P('research').rglob('README.md'):
    for link in re.findall(r'\]\(([^)]+)\)',file.read_text(encoding='utf8')):assert (file.parent/link).exists(),link

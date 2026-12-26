from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
R=Path('experiments/g_audit')
out=Image.new('RGB',(1280,576),'white')
d=ImageDraw.Draw(out)
for j,name in enumerate(['f_geometry','f_appearance']):
    for i,(mode,clip,title) in enumerate([('original',False,'Original'),('original',True,'Cube only'),('direct',True,'Direct reset · cube'),('mse',True,'MSE reset · cube'),('tau',False,'Optical thickness')]):
        p=R/f'{name}-G3-{mode}'
        im=Image.open((p/'clipped' if clip else p)/'test32.png')
        out.paste(im.crop((256,0,512,128)),(i*256,j*288+31))
        out.paste(im.crop((0,0,256,128)),(i*256,j*288+160))
        d.text((i*256+5,j*288+4),title,fill='#153654',font=ImageFont.truetype('arial.ttf',18))
out.save(R/'clip.png')

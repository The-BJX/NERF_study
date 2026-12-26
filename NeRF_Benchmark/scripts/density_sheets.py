from density_stats import *
font=ImageFont.truetype('arial.ttf',17)
palette=mpl.colormaps['inferno'](np.linspace(0,1,256),bytes=True)[:,:3].flatten().tolist()
def tile(a):
    x=np.clip((np.log10(np.maximum(a[::-1],.01))+2)*51,0,255).astype('uint8')
    return Image.fromarray(x)
def canvas(w,h):
    im=Image.new('P',(w,h),0);im.putpalette(palette)
    return im,ImageDraw.Draw(im)
def text(draw,xy,s): draw.text(xy,s,font=font,fill=255)
def legend(im,d,y):
    im.paste(Image.fromarray(np.tile(np.arange(256,dtype='uint8'),(12,1))),(12,y))
    text(d,(280,y-5),'0.01  to  1000   |   log scale   |   normalized density')
if __name__=='__main__':
    for j,name in enumerate(names):
        ks=tags(j)
        vol=[volume(j,k) for k in ks]
        for k,v in zip(ks,vol):
            im,d=canvas(1044,1168)
            text(d,(10,6),titles[j]+'   /   '+labels[k]+'    |    horizontal sections from bottom to top')
            for i,z in enumerate(range(8,256,16)):
                x,y=4+i%4*260,34+i//4*282
                im.paste(tile(v[z]),(x,y));text(d,(x+5,y+256),f'z = {(z+.5)/256-.5:+.3f}')
            legend(im,d,1149)
            im.convert('RGB').save(R/f'{name}_{k}_sheet.png')
        frames=[]
        for z in range(0,256,4):
            im,d=canvas(784,910)
            text(d,(8,5),f'{titles[j]}    /    horizontal section    /    z = {(z+.5)/256-.5:+.3f}')
            for i,(k,v) in enumerate(zip(ks,vol)):
                x,y=4+i%3*260,32+i//3*282
                text(d,(x+2,y),labels[k])
                im.paste(tile(v[z]),(x,y+22))
            if j<2:
                text(d,(266,596),'Analytic solid')
                im.paste(tile(np.load(R/(name+'_mask.npy'),mmap_mode='r')[z]*1000.),(264,618))
            legend(im,d,889)
            frames.append(im)
        frames[0].save(R/(name+'.gif'),save_all=True,append_images=frames[1:],duration=120,loop=0,optimize=False)
        print(name,flush=True)

"""Full-resolution evidence and paired charts, including negative values."""
from types import SimpleNamespace
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from oracle_figures import panel,save,heat,window,PALETTE


def panels(folder,t,ims,r):
    d,f=ims['D'],ims['F']
    a,b=d['valid'],f['valid']
    both=a&b
    changed=both & (d['src']!=f['src'])
    selected=r['sel_D']!=r['sel_F']
    cells=(a & selected[d['cell']]) | (b & selected[f['cell']])
    delta=np.zeros_like(t.gt)
    delta[b&~a]=[26,204,104]
    delta[a&~b]=[235,0,164]
    sources={name:np.where(im['valid'][...,None],PALETTE[im['src']],0).astype('uint8') for name,im in ims.items()}
    def mark(mask):
        return np.where(mask[...,None],[250,198,57],d['rgb']*.29).astype('uint8')
    change=heat(t,d,f,both)
    save(folder/'target.png',t.gt)
    for name,im in ims.items():
        save(folder/(name+'.png'),im['rgb'])
        save(folder/(name+'_valid.png'),im['valid'])
    for name,v in dict(U=t.U,M=t.M,M2=t.M2,D_source=sources['D'],F_source=sources['F'],
                       new=b&~a,lost=a&~b,changed_cell=cells,changed_source=changed,gain=change).items():
        save(folder/(name+'.png'),v)
    items=[('Target',t.gt),('D   /   distance',d['rgb']),('F   /   filtered',f['rgb']),
           ('P+   /   parent',ims['P+']['rgb']),('PF   /   filtered parent',ims['PF']['rgb']),('Selected cell changed',mark(cells)),
           ('D   /   source',sources['D']),('F   /   source',sources['F']),('Winner source changed',mark(changed)),
           ('New green   /   lost pink',delta),('MAE gain   /   +/-32',change),('M teal   /   M2 gold',
           np.where(t.M2[...,None],[242,187,67],np.where(t.M[...,None],[33,170,171],t.gt*.22)).astype('uint8'))]
    panel(folder/'compare.png',items,3)
    crop=window(changed)
    if crop:
        x,y,n=crop
        panel(folder/'crop.png',[(label,img[y:y+96,x:x+96]) for label,img in items],3,3)
    (folder/'crop.txt').write_text(('x y changed_pixels\n%d %d %d'%crop if crop else 'No source change')+'\n')


def demo_panel(root):
    def patch(v):
        return np.full((132,196,3),v,'uint8')
    items=[]
    for target,delta in [(128,'+32'),(160,'-32')]:
        items.extend([(f'Target {target}',patch(target)),('D selects A   /   160',patch(160)),
                      ('F selects B   /   128',patch(128)),('MAE gain   '+delta,patch([47,136,255] if delta=='+32' else [255,139,47]))])
    panel(root/'synthetic.png',items,4)


def chart(root,name,title,subtitle,labels,series):
    w=510
    h=144+len(labels)*40
    im=Image.new('RGB',(w*len(series)+142,h),'#f3f7fb')
    g=ImageDraw.Draw(im)
    def text(x,y,s,size=16,color='#193247'):
        g.text((x,y),str(s),font=ImageFont.load_default(size=size),fill=color)
    text(22,12,title,25)
    text(22,47,subtitle)
    for i,label in enumerate(labels):
        text(22,112+i*40,label,17)
    for j,(label,values) in enumerate(series):
        x=134+j*w
        text(x,79,label,18)
        nums=[v for v in values if v is not None]
        low=min([0]+nums)
        high=max([0]+nums)
        def coord(v):
            return x+int(372*(v-low)/max(high-low,1e-12))
        for i,value in enumerate(values):
            y=114+i*40
            g.rectangle((x,y,x+372,y+16),fill='#e1eaef')
            if value is not None:
                a,b=sorted([coord(0),coord(value)])
                color=('#197973' if labels[i]=='F' else '#3877a6') if value>=0 else '#c5652a'
                g.rectangle((a,y,b,y+16),fill=color)
            g.line((coord(0),y-2,coord(0),y+18),fill='#223f55')
            text(x+382,y-2,'n/a' if value is None else f'{value:.5f}',15)
    im.save(root/(name+'.png'))

"""Lossless native-resolution panels and descriptive charts."""
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from oracle_core import PLUS,D,QO,DO,NAMES,ae

PALETTE=np.uint8([[0,147,164],[234,171,37],[129,102,209],[219,80,113],[123,191,90]])
BLUE=np.array([47,136,255])
ORANGE=np.array([255,139,47])
PINK=[255,0,189]


def save(file,a):
    if a.dtype==bool:
        a=a.astype('uint8')*255
    Image.fromarray(a).save(file,compress_level=2)


def panel(path,items,cols,zoom=1):
    h,w=items[0][1].shape[:2]
    h,w=h*zoom,w*zoom
    im=Image.new('RGB',(cols*(w+4)+12,12+((len(items)+cols-1)//cols)*(h+34)),(19,29,40))
    draw=ImageDraw.Draw(im)
    for i,(text,a) in enumerate(items):
        x=8+(i%cols)*(w+4)
        y=6+(i//cols)*(h+34)
        font=ImageFont.load_default(size=min(17,max(10,int(w/(len(text)*.58)))))
        draw.text((x+3,y+5),text,font=font,fill='#deeff6')
        im.paste(Image.fromarray(a).resize((w,h),Image.Resampling.NEAREST),(x,y+29))
    im.save(path,compress_level=2)


def synthetic(folder,panels):
    items=[]
    for case,t,ims in panels:
        rgb=t.store.pts['rgb']
        row=[(case+' / GT',t.gt),('A',rgb[[0,2]][None]),('B',rgb[[1,3]][None])]
        src=[('A teal / B gold',np.zeros_like(t.gt)),('A',PALETTE[[0,0]][None]),('B',PALETTE[[1,1]][None])]
        for name,im in ims.items():
            row.append((name,im['rgb']))
            src.append((name+' source',PALETTE[t.view[im['choice']]][None]))
        items+=row+src
    panel(folder/'wall.png',items,7,105)


def window(mask):
    if not mask.any():
        return None
    c=np.pad(mask.astype(int).cumsum(0).cumsum(1),((1,0),(1,0)))
    n=c[96:,96:]-c[:-96,96:]-c[96:,:-96]+c[:-96,:-96]
    y,x=np.unravel_index(n.argmax(),n.shape)
    return int(x),int(y),int(n[y,x])


def heat(t,left,right,mask):
    delta=(ae(left['rgb'],t.gt)-ae(right['rgb'],t.gt))/3
    alpha=np.minimum(np.abs(delta)/32,1)[...,None]
    return np.where(mask[...,None],(1-alpha)*220+alpha*np.where(delta[...,None]>0,BLUE,ORANGE),0).astype('uint8')


def boundaries(c):
    border=np.zeros_like(c,bool)
    border[1:] |= c[1:]!=c[:-1]
    border[:,1:] |= c[:,1:]!=c[:,:-1]
    return border & (c>=0)


def export(folder,t,im,key):
    ok=im['valid']
    w=im['winner'][ok]
    src=np.zeros_like(t.gt)
    src[ok]=PALETTE[t.store.pts['source_frame'][w]]
    cell=np.full(ok.shape,-1,int)
    cell[ok]=t.store.cell_per_point[w]
    edge=boundaries(cell)
    save(folder/(key+'_rgb.png'),im['rgb'])
    save(folder/(key+'_source.png'),src)
    save(folder/(key+'_mask.png'),ok)
    save(folder/(key+'_edges.png'),edge)
    return src,edge


def sheets(folder,tag,t,items,cols):
    panel(folder/(tag+'.png'),items,cols)
    loc=window(t.M2)
    if loc:
        x,y,n=loc
        (folder/'crop.txt').write_text(f'x={x} y={y} side=96 M2={n}')
        panel(folder/(tag+'_crop.png'),[(k,a[y:y+96,x:x+96]) for k,a in items],cols,3)


def draw_b(folder,t,ims,examples):
    save(folder/'GT.png',t.gt)
    for k in ('U','M','M2','shared'):
        save(folder/(k+'.png'),getattr(t,k))
    overlay=t.gt.astype(float)*.25
    overlay[t.M]=.48*t.gt[t.M]+.52*np.array([27,181,188])
    overlay[t.M2]=.32*t.gt[t.M2]+.68*np.array([255,193,40])
    overlay=overlay.astype('uint8')
    save(folder/'support.png',overlay)
    rgb=[('8B   |   Reference',t.gt)]
    src=[('M teal / M2 gold / dim excluded',overlay)]
    delta=heat(t,ims[QO],ims[DO],t.M)
    save(folder/'exact_difference.png',delta)
    edge=[('D-Oracle vs P+-Oracle   |   blue better',delta)]
    for k,im in ims.items():
        a,b=export(folder,t,im,'B_'+k)
        rgb.append((k,im['rgb']))
        src.append((k+'   |   source',a))
        c=im['rgb']//2
        c[b]=255
        edge.append((k+'   |   cell edges',c))
    sheets(folder,'fixed',t,rgb+src+edge,5)
    if examples:
        pid=examples[0]
        region=t.M2 & (t.parent[t.owner]==pid)
        out=np.zeros_like(t.gt)
        out[region]=src[-1][1][region]
        cells=np.unique(t.owner[region])
        links=[f'{c},{t.view[ims[DO]["choice"][c]]},{t.area[c]}' for c in cells]
        (folder/'parent_example.csv').write_text('cell,view,M_pixels\n'+'\n'.join(links)+'\n')
        panel(folder/'parent_example.png',[('Reference',t.gt),(f'Parent {pid}   |   M2 source',out),
                                           ('D-Oracle   |   source',src[-1][1])],3)


def draw_c(folder,t,ims):
    a,b=ims[D],ims[DO]
    joint=a['valid']&b['valid']
    changes=heat(t,a,b,joint)
    added=b['valid']&~a['valid']
    lost=a['valid']&~b['valid']
    changes[added]=[45,230,151]
    changes[lost]=PINK
    save(folder/'added.png',added)
    save(folder/'lost.png',lost)
    save(folder/'full_difference.png',changes)
    rgb=[('8C   |   Reference   |   lambda 64',t.gt)]
    src=[('D to D-Oracle   |   green added / pink lost',changes)]
    holes=[('U   |   reachable pixels',np.repeat(t.U[...,None],3,2).astype('uint8')*255)]
    for k,im in ims.items():
        a,_=export(folder,t,im,'C_'+k)
        gap=t.U&~im['valid']
        c=im['rgb']//2
        c[gap]=PINK
        save(folder/('C_'+k+'_holes.png'),gap)
        rgb.append((k,im['rgb']))
        src.append((k+'   |   source',a))
        holes.append((k+'   |   holes',c))
    sheets(folder,'full',t,rgb+src+holes,7)


def bars(path,title,subtitle,panes,labels,series):
    # Independent horizontal scales for different supports. No cross-mask lines.
    w=660
    height=145+len(labels)*(40+len(series)*30)
    im=Image.new('RGB',(w*len(panes),height),'#f4f7f9')
    draw=ImageDraw.Draw(im)
    def txt(x,y,s,size=17,color='#172d42'):
        draw.text((x,y),s,font=ImageFont.load_default(size=size),fill=color)
    txt(22,13,title,27)
    txt(22,51,subtitle,16)
    for col,(header,values) in enumerate(panes):
        x=w*col+22
        txt(x,88,header,21)
        limit=max([v for row in values for v in row if v is not None]+[1e-9])
        y=124
        for label,row in zip(labels,values):
            txt(x,y,label,17)
            y+=26
            for i,(k,v) in enumerate(zip(['M','M2'] if header.startswith('Area') else series,row)):
                txt(x+8,y,k,15)
                draw.rectangle((x+166,y+2,x+520,y+17),fill='#e3e9ef')
                if v is not None and v>0:
                    draw.rectangle((x+166,y+2,x+166+354*v/limit,y+17),fill=['#167b88','#ec8643','#6056ae','#416aa2','#a64b68','#319457'][i])
                txt(x+531,y,'n/a' if v is None else f'{v:.4f}',15)
                y+=30
            y+=14+30*(len(series)-len(row))
    im.save(path)


def charts(root,summary,scenes,lambdas):
    data={(r['table'],r['scope'],r['method'],r['lambda'],r['metric']):r['mean'] for r in summary}
    def get(s,k):
        return data.get(('support',s,'all','',k))
    bars(root/'fixed_gains.png','8B   |   Exact gains on M','RGB MAE decrease, same support within each image. M2 is the selectable part of M.',
         [('MAE decrease',[[get(s,k) for k in ('D_room','parent_room','additional_gain')] for s in scenes]),
          ('Area (% of image)',[[get(s,k) for k in ('M_pct','M2_pct')] for s in scenes])],scenes,
         ['D to D-Oracle','P+ to P+-Oracle','Extra cell gain'])
    # Area bars have a different legend; render separately for clarity.
    bars(root/'area.png','8B   |   Pixel support','Percentage of the full image',
         [('Coverage (%)',[[get(s,k) for k in ('U_pct','M_pct','M2_pct')] for s in scenes])],scenes,['U','M','M2'])
    for lam in lambdas:
        labels=scenes+(['equal_weight_5'] if len(scenes)==5 else [])
        panels=[(header,[[data.get(('full',s,k,lam,metric)) for k in NAMES] for s in labels])
                for header,metric in [('Coverage (%)','coverage_pct'),('Six-way common MAE','common_mae')]]
        bars(root/f'lambda_{lam}.png',f'8C   |   Hole cost {lam}',
             'Coverage uses the full frame. Common MAE uses the six-way intersection at this penalty only.',panels,labels,NAMES)

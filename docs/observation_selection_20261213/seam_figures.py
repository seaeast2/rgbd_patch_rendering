import numpy as np
from PIL import Image,ImageDraw,ImageFont
from seam_metrics import P,D,measure,pairs
import run_study as study

colors=np.uint8([[230,95,65],[58,200,148],[70,140,250],[240,207,74],[192,117,218],[0,0,0]])
palette=np.uint8([[65,65,65],[35,130,250],[255,135,0],[175,80,210],[0,0,0]])


def save(file,a):
    Image.fromarray(a).save(file)


def panel(file,items,cols,zoom=1):
    h,w=items[0][1].shape[:2]
    h,w=h*zoom,w*zoom
    canvas=Image.new('RGB',(cols*w,(h+26)*((len(items)+cols-1)//cols)),(24,28,35))
    draw=ImageDraw.Draw(canvas)
    for i,(title,img) in enumerate(items):
        x,y=i%cols*w,i//cols*(h+26)
        draw.text((x+6,y+4),title,font=ImageFont.load_default(size=15))
        canvas.paste(Image.fromarray(img).resize((w,h),Image.Resampling.NEAREST),(x,y+26))
    canvas.save(file)


def figures(folder,gt,imgs,code,diff,corrected=None):
    m=code!=4
    heat=np.zeros_like(gt)
    heat[m]=235
    t=np.clip(np.abs(diff)/32,0,1)[...,None]
    heat=np.where(m[...,None],heat*(1-t)+np.where((diff>0)[...,None],[255,84,18],[30,116,255])*t,0).astype('uint8')
    items=[('Reference',gt),(P,imgs[P]['rgb']),(D,imgs[D]['rgb']),
           ('Orange D only | blue P only | purple both',palette[code]),
           *[(key+' source',colors[imgs[key]['src']]) for key in (P,D)],
           ('MAE D - P [-32 blue, +32 orange]',heat)]
    if corrected:
        items.extend((k+' corrected',corrected[k]['rgb']) for k in (P,D))
    panel(folder/'overview.png',items,3)
    integral=np.pad((code==2).cumsum(0).cumsum(1),((1,0),(1,0)))
    count=integral[96:,96:]-integral[96:,:-96]-integral[:-96,96:]+integral[:-96,:-96]
    y,x=np.unravel_index(count.argmax(),count.shape)
    panel(folder/'crop.png',[(k,img[y:y+96,x:x+96]) for k,img in items],3,4)
    (folder/'crop.txt').write_text(f'x={x} y={y} size=96 distance_only={count[y,x]}')
    save(folder/'groups.png',palette[code])
    save(folder/'error_difference.png',heat)


def selection():
    obs=dict(piece_id=np.repeat(np.arange(16),2),view_id=np.tile([0,2,0,1],8),
             local_patch_id=np.arange(32))
    cells=dict(parent_id=np.zeros(16,int),piece_id=np.arange(16),candidate_first=np.arange(0,32,2))
    args=obs,cells,np.ones(32,bool),np.array([3.,2.,1.])
    a=obs['view_id'][study.camera_parent(*args)]
    b=obs['view_id'][study.renderer.select('B4',*args)[0]]
    assert np.array_equal(a,np.tile([2,0],8)) and np.array_equal(b,np.tile([2,1],8))
    return {P:a,D:b}


def synthetic(folder):
    h,w=192,320
    y,x=np.indices((h,w))
    gt=np.full((h,w,3),128,np.uint8)
    depth=np.full((h,w),4.)
    rows=[]
    def add(case,src,levels,truth=gt,**desc):
        plane=np.choose(src,levels)
        rgb=np.repeat(np.rint(plane).clip(0,255).astype('uint8')[...,None],3,axis=2)
        im=dict(rgb=rgb,src=src,valid=depth>0)
        stats=measure(truth,im,im,radius=False)[0]
        row=dict(case=case,**desc,A=int((src==0).sum()),B=int((src==1).sum()),C=int((src==2).sum()),
                 depth=4,coverage=100,omega=stats['omega'])
        row.update({k:stats['distance_'+k] for k in ['mae','edges','R','S','J','median','p95','H','G']})
        rows.append(row)
        return row,rgb
    layouts=[(n,flip,(x//(20*n))%2 ^ flip) for n in (8,4,2,1) for flip in (0,1)]
    for pct in [0,5,10,20,30]:
        for sign in ([1,-1] if pct else [1]):
            level=128*(1+sign*pct/100)
            for target in (['A','B','both'] if pct else ['none']):
                levels=[level if target in (k,'both') else 128 for k in 'AB']
                for n,flip,s in layouts+[(0,k,np.full_like(x,k)) for k in (0,1)]:
                    add('global',s,levels,pct=pct,sign=sign,target=target,run=n,flip=flip)
    def stripe(c):
        return np.rint(128+32*np.exp(-.5*((x/w-c)/.1)**2))
    ref=np.repeat(stripe(.5).astype('uint8')[...,None],3,2)
    panels=[]
    for n,flip,s in layouts:
        desc=dict(run=n,flip=flip)
        row,rgb=add('check25',s,[128,160],**desc)
        assert row['mae']==16 and row['J']==32 and row['omega']==122368
        assert row['edges']==192*(16//n-1) and row['S']==row['edges']*32/122368
        assert add('inverse25',s,[128,160/1.25],**desc)[0]['mae']==0
        same=add('same25',s,[160,160],**desc)[0]
        assert same['mae']==32 and same['S']==0
        if n in (8,1) and not flip:
            e=np.zeros_like(gt)
            e[:,1:]=np.abs(np.diff(rgb.astype(float),axis=1))*7
            panels.extend([('RGB',rgb),('Source',colors[s]),('Residual jump x7',e)])
        for swap in (0,1):
            levels=[stripe(.3),stripe(.7)][::1-2*swap]
            add('local',s,levels,ref,swap=swap,**desc)
            ratio=np.median(np.log(levels[1])-np.log(levels[0]))
            add('local_global_fit',s,[a*np.exp(t*ratio/2) for a,t in zip(levels,[1,-1])],ref,swap=swap,**desc)
    for key,choices in selection().items():
        for case,levels in [('A=C',[128,160,128]),('B=C',[160,128,128])]:
            add('selection',choices[x//20],levels,method=key,equal=case)
    panel(folder/'check25.png',panels,3)
    for metric in ['mae','S']:
        chart=Image.new('RGB',(740,410),'white')
        draw=ImageDraw.Draw(chart)
        font=ImageFont.load_default(size=17)
        top=20 if metric=='mae' else 1
        for i in range(6):
            yy=350-i*60
            draw.line((65,yy,605,yy),'#ccd2dc')
            draw.text((10,yy-10),f'{top*i/5:g}','black',font)
        for i,n in enumerate([8,4,2,1]):
            pts=[]
            for pct in [0,5,10,20,30]:
                val=np.mean([r[metric] for r in rows if r['case']=='global' and r['run']==n and r['pct']==pct and r['target']!='both'])
                pts.append((65+pct*18,350-val*300/top))
                draw.text((pts[-1][0]-6,356),str(pct),'black',font)
            col=tuple(map(int,colors[i]))
            draw.line(pts,col,10-2*i)
            draw.text((618,60+35*i),f'{16//n-1} lines',col,font)
        draw.text((55,12),metric+'   |   single-source gain change, averaged over signs and swaps','black',font)
        draw.text((270,383),'Deviation (%)','black',font)
        chart.save(folder/(metric+'.png'))
    return rows

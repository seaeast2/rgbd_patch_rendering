"""Plot measured arrays only. Keep originals and masks separate from annotated panels."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from oracle_figures import panel,window,PALETTE,BLUE,ORANGE,boundaries,save
from partition_input import simulate,SHAPE
from partition_truth import reference
from partition_summary import PHASES
from selection_pipeline import read

REP=('corridor/0700','office/0220','pipes/0645','meadow/6541','terrace/0283')


def png(f):
    with Image.open(f) as im:
        return np.array(im)


def budget(root,scene,delta):
    folder=root/(scene+'_%+d'%delta)
    corr=read(folder/'correspondence.csv')
    ret=read(folder/'retention.csv')
    points={r['method']:(int(r['regions']),float(r['match_rate']),float(r['cross_error']),
             *[np.mean([float(x[k]) for x in ret if x['method']==r['method']]) for k in ('all_missing','multi_duplicate')]) for r in corr}
    names=['Vhalf','V','Vdouble','Ahalf','A','Adouble','S']
    colors={'S':'#b43162','V':'#026e98','A':'#c2730f'}
    im=Image.new('RGB',(1450,936),'#f8fafc')
    g=ImageDraw.Draw(im)
    def txt(x,y,text,size=17,fill='#203549'):
        g.text((x,y),text,font=ImageFont.load_default(size=size),fill=fill)
    txt(35,16,f'{scene}    /    depth change {delta:+d}%      ·      measured nonempty regions',28)
    txt(36,59,'V  fixed voxels',18,colors['V'])
    txt(240,59,'A  octree',18,colors['A'])
    txt(410,59,'S  footprint',18,colors['S'])
    txt(600,59,'Vertical gray bar at V: 8 phase range, not a confidence interval')
    xmax=max(points[n][0] for n in names)
    for i,title in enumerate(['Same-location match (%)','Cross-surface boundary error (%)',
                              'All locations missing (%)','Multiple observations retained (%)']):
        left=86+i%2*720
        top=150+i//2*402
        txt(left,top-48,title,21)
        peak=max(points[n][i+1] for n in names+PHASES)
        step=1 if peak<=4 else 5 if peak<=20 else 10 if peak<=40 else 25
        ymax=step*4 if i else 100
        bottom=top+288
        def xy(n):
            p=points[n]
            return left+round(p[0]*592/xmax),bottom-round(p[i+1]*288/ymax)
        for j in range(5):
            y=bottom-72*j
            g.line((left,y,left+592,y),fill='#d1dce4')
            txt(left-48,y-10,str(int(ymax*j/4)))
        for x in sorted(set(round(xmax*j/5) for j in range(6))):
            txt(left+x*592/xmax-6,bottom+10,str(x))
        txt(left+222,bottom+32,'Region count',15)
        x=xy('V')[0]
        ys=[xy(n)[1] for n in PHASES]
        g.line((x,min(ys),x,max(ys)),fill='#96a3b0',width=6)
        for method in ['V','A']:
            group=[n for n in names if n.startswith(method)]
            g.line([xy(n) for n in group],fill=colors[method],width=2)
        for name in names:
            x,y=xy(name)
            color=colors[name[0]]
            if name=='S':
                g.polygon([(x,y-10),(x+10,y),(x,y+10),(x-10,y)],fill=color)
            elif name[0]=='A':
                g.rectangle((x-6,y-6,x+6,y+6),outline=color,width=3)
            else:
                g.ellipse((x-6,y-6,x+6,y+6),fill=color)
    im.save(folder/'budget.png')


def synthetic(root):
    wall=root/'W_+0'
    items=[]
    for name in ('ALL','ONE','P','V','A','S'):
        with np.load(wall/'left'/(name+'_retention.npz')) as a:
            y,x=np.divmod(a['key'],512)
            pic=np.zeros((192,416,3),'uint8')
            pic[y,x-x.min()]=np.uint8([[223,29,136],[207,216,224],[246,139,42]])[np.minimum(2,a['count'])]
        items.append((name,pic))
    panel(root/'retention.png',items,3,2)
    for case in ('Bsame','T'):
        folder=root/(case+'_+3')
        views,_,truth=simulate(case,3)
        t=reference(truth)
        z=views[1]['depth']
        plain=np.repeat(np.where(truth['surface'][1],195,86)[...,None],3,2).astype('uint8')
        depth=np.repeat(np.clip((z-3.1)/1.1*255,0,255)[...,None],3,2).astype('uint8')
        panels=[('True surfaces   /   center',plain),('Observed camera depth',depth)]
        for name in ('V','S'):
            label=np.load(folder/(name+'.npz'))['region']
            a=label.reshape(3,*SHAPE)[1]
            edge=np.where(boundaries(a)[...,None],np.uint8([255,208,30]),plain)
            panels.append((name+'   /   region edges',edge))
        # Project error endpoints onto the center input by their true keys.
        for name in ('V','S'):
            label=np.load(folder/(name+'.npz'))['region']
            for kind,(a,b),equal,color in [('merge',t.cross,True,[252,102,27]),('split',t.pairs,False,[61,178,255])]:
                bad=(label[a]==label[b])==equal
                keys=np.unique(t.q[np.r_[a[bad],b[bad]]])
                mask=np.isin(t.q.reshape(3,*SHAPE)[1],keys)
                pic=np.where(mask[...,None],np.uint8(color),plain)
                panels.append((f'{name}   /   {kind}   ({bad.sum()} pairs)',pic))
        panel(folder/'errors.png',panels,4)
        panel(folder/'errors_crop.png',[(label,v[32:160,96:224]) for label,v in panels],4,3)
        budget(root,case,3)
    folder=root/'Wbias_+0'
    view=np.load(folder/'original_ids.npz')['view']
    for frame in ('left','right'):
        sub=folder/frame
        items=[]
        gt=png(sub/'target.png')
        for name in ('V','V111','Vrot'):
            win=np.load(sub/(name+'_D_output.npz'))['winner']
            labels=np.load(folder/(name+'.npz'))['region']
            only=win>=0
            region=labels[win]
            edges=boundaries(np.where(only,region,-1))
            edges=np.where(only[...,None],np.where(edges[...,None],[242,198,49],[51,69,94]),0).astype('uint8')
            src=np.where(only[...,None],PALETTE[view[win]],0).astype('uint8')
            rgb=png(sub/(name+'_D.png'))
            err=np.abs(rgb.astype(int)-gt).mean(2)
            err=np.where(only[...,None],np.uint8(np.minimum(err/32,1)[...,None]*ORANGE),0)
            items.extend([(name+'   /   target',gt),('Region edges',edges),('Source',src),('RGB',rgb),('Absolute error   /   32',err)])
        panel(sub/'grid.png',items,5)


def real(root):
    for dest in sorted(root.glob('*/*/render.ok')):
        folder=dest.parent
        gt=png(folder/'target.png')
        items=[('Target',gt)]
        view=np.load(folder.parent/'original_ids.npz')['view']
        masks={}; colors={}
        for name in ('ALL','ONE','P','V','A','S'):
            im=png(folder/(name+'_D.png'))
            masks[name]=png(folder/(name+'_D_mask.png'))>0
            colors[name]=im
            items.append((name+'   /   D',im))
        a,b=masks['V'],masks['S']
        diff=(abs(colors['V'].astype(int)-gt)-abs(colors['S'].astype(int)-gt)).mean(2)
        alpha=np.minimum(abs(diff)/32,1)[...,None]
        heat=np.where((a&b)[...,None],220*(1-alpha)+alpha*np.where(diff[...,None]>0,BLUE,ORANGE),0).astype('uint8')
        change=np.zeros_like(gt)
        change[b&~a]=[16,192,101]
        change[a&~b]=[225,0,146]
        items.extend([('S only green   /   V only pink',change),('S vs V MAE gain   /   +/-32',heat)])
        for name in ('V','A','S'):
            w=np.load(folder/(name+'_D_output.npz'))['winner']
            items.append((name+'   /   source',np.where((w>=0)[...,None],PALETTE[view[w]],0).astype('uint8')))
        panel(folder/'comparison.png',items,3)
        crop=window(a^b)
        if crop:
            x,y,n=crop
            panel(folder/'crop.png',[(k,v[y:y+96,x:x+96]) for k,v in items],3,3)
        (folder/'crop.txt').write_text(('x y differing_pixels\n%d %d %d'%crop if crop else 'No coverage difference')+'\n')

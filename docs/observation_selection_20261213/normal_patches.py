"""Experiment 4: change initial patch costs only. No writes to input folders."""
from pathlib import Path
from datetime import datetime
import argparse
import csv
import json
import zipfile
import numpy as np
from PIL import Image

MODES = "ABCDE"


def segment(n, a, b, weight, minimum=1000):
    # Same two passes and edge order as the original graph.cpp (k=1).
    w = np.asarray(weight, np.float32)
    if not np.isfinite(w).all():
        raise ValueError("Invalid costs")
    order = np.argsort(w, kind="stable")
    aa, bb, ww = a[order].tolist(), b[order].tolist(), w[order].tolist()
    parent = list(range(n))
    sizes = [1]*n
    limit = [1.0]*n

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for cleanup in (False, True):
        for i, j, cost in zip(aa, bb, ww):
            x, y = root(i), root(j)
            if x == y:
                continue
            if cleanup:
                if min(sizes[x], sizes[y]) >= minimum:
                    continue
            elif cost > min(limit[x], limit[y]):
                continue
            if sizes[x] < sizes[y]:
                x, y = y, x
            parent[y] = x
            sizes[x] += sizes[y]
            if not cleanup:
                limit[x] = float(np.float32(cost + float(np.float32(1/sizes[x]))))
    return np.unique([root(i) for i in range(n)], return_inverse=True)[1].ravel()+1


def normals(xyz, z):
    # One-sided differences toward the smaller depth jump, with consistent sign.
    directions = []
    for axis in (1, 0):
        lo, hi = np.roll(z, 1, axis), np.roll(z, -1, axis)
        if axis == 1:
            lo[:, 0] = hi[:, -1] = np.nan
        else:
            lo[0] = hi[-1] = np.nan
        l, r = np.abs(z-lo), np.abs(z-hi)
        left = np.isfinite(l) & (~np.isfinite(r) | (l <= r))
        d = np.where(left[..., None], xyz-np.roll(xyz, 1, axis),
                     np.roll(xyz, -1, axis)-xyz)
        d[~(np.where(left, l, r) <= .05*z)] = np.nan
        directions.append(d)
    n = np.cross(*directions)
    length = np.linalg.norm(n, axis=2)
    n /= np.where(length > 1e-12, length, np.nan)[..., None]
    n[(n*xyz).sum(2) > 0] *= -1
    return n


def patches(z, k, rgb, folder, name, truth=None, original=None):
    h, w = z.shape
    valid = np.isfinite(z) & (z > 0)
    idx = np.arange(z.size).reshape(z.shape)
    a = np.r_[idx[:, :-1].ravel(), idx[:-1].ravel()]
    b = np.r_[idx[:, 1:].ravel(), idx[1:].ravel()]
    keep = valid.ravel()[a] & valid.ravel()[b]
    a, b = a[keep], b[keep]
    y, x = np.indices(z.shape)
    xyz = (np.stack([x, y, np.ones_like(x)], -1) @ np.linalg.inv(k).T)*z[..., None]
    n = normals(xyz, z).reshape(-1, 3)
    usable = np.isfinite(n[a]).all(1) & np.isfinite(n[b]).all(1)
    if truth is None:
        import cv2
        lab = cv2.cvtColor(rgb.astype(np.float32)/255, cv2.COLOR_RGB2LAB).reshape(-1, 3)
        color = np.linalg.norm(lab[a]-lab[b], axis=1)/25.
    else:
        color = np.zeros(len(a))
    logz = np.log(z.ravel()/np.median(z[valid]))
    depth = 4*np.abs(logz[a]-logz[b])
    cos = np.clip((n[a]*n[b]).sum(1), -1, 1)
    angle = np.arccos(np.where(cos > 1-1e-12, 1., cos))/np.pi
    delta = xyz.reshape(-1, 3)[a]-xyz.reshape(-1, 3)[b]
    plane = (np.abs((delta*n[a]).sum(1))+np.abs((delta*n[b]).sum(1)))/(z.ravel()[a]+z.ravel()[b])
    plane[plane < 1e-12] = 0
    labels, rows, panels = {}, [], [rgb]
    near, far = np.percentile(z[valid], [1, 99])
    gray = np.clip((z-near)/max(far-near, 1e-9), 0, 1)
    panels.append(np.repeat((np.nan_to_num(gray)*255).astype('uint8')[..., None], 3, 2))
    panels.append((np.nan_to_num(n.reshape(h, w, 3)*.5+.5)*255).astype('uint8'))
    for m, feature in zip(MODES, (depth, angle, depth+angle, 4*plane+angle, 4*plane)):
        label = segment(z.size, a, b, color+np.where(usable, feature, depth))
        label[~valid.ravel()] = 0
        labels[m] = label.astype(np.int32)
        edge = label[a] != label[b]
        row = dict(source=name, mode=m, patches=len(np.unique(label[valid.ravel()])),
                   cut_pct=100*edge.mean(), fallback_pct=100*(~usable).mean(),
                   inside_cut_pct=None, true_edge_kept_pct=None, kept_1px_pct=None, original_edge_diff=None)
        if truth is not None:
            boundary = truth.ravel()[a] != truth.ravel()[b]
            row['inside_cut_pct'] = 100*edge[~boundary].mean()
            if boundary.any():
                row['true_edge_kept_pct'] = 100*edge[boundary].mean()
                # Both reference boundaries are vertical, away from image borders.
                horizontal = edge[:h*(w-1)].reshape(h, w-1)
                col = np.flatnonzero(truth[0,:-1] != truth[0,1:])[0]
                row['kept_1px_pct'] = 100*horizontal[:,col-1:col+2].any(1).mean()
        if m == 'A' and original is not None:
            row['original_edge_diff'] = int(np.count_nonzero((original[a]!=original[b]) != edge))
        rows.append(row)
        overlay = rgb.copy()
        overlay.reshape(-1, 3)[b[edge]] = [255, 48, 20]
        panels.append(overlay)
    Image.fromarray(np.vstack([np.hstack(panels[:4]), np.hstack(panels[4:])])).save(folder/(name+'.png'))
    np.savez_compressed(folder/(name+'.npz'), **{m:L.reshape(h,w) for m,L in labels.items()})
    return labels, rows


def demo(folder, rows):
    h, w = 96, 160
    y, x = np.indices((h, w))
    k = np.array([[160., 0, -20], [0, 160., 47.5], [0, 0, 1.]])
    side = 160./(x+20)
    rgb = np.full((h,w,3), 190, np.uint8)
    for name, z, truth in [('wall', side, x < 0),
                           ('noisy_wall', side*(1+np.random.default_rng(42).normal(0,.002,side.shape)),x < 0), ('corner', np.minimum(side, 160./100.5), x <= 80),
                           ('step', np.where(x < 80, 2., 4.), x < 80)]:
        labels, record = patches(z, k, rgb, folder, name, truth)
        rows.extend(record)
        if name == 'wall' and (record[1]['patches'] != 1 or record[3]['patches'] != 1):
            raise RuntimeError('Ideal plane test failed')
        if name == 'step' and record[0]['true_edge_kept_pct'] != 100:
            raise RuntimeError('Depth step test failed')
        print(name, [r['patches'] for r in record])


def real(scene, folder, args, rows, results):
    import run_study as study
    from scene_io import load_scene
    data = load_scene(args.results or study.repo/'results', args.images, scene)
    points = data['points']
    views = []
    all_labels = []
    for i, camera in enumerate(data['view_data']):
        use = points['source_frame'] == i
        ids = points['source_pixel'][use].astype(int)
        shape = tuple(camera['grid_hw'])
        k, e = np.array(camera['K']), np.array(camera['world_to_camera'])
        z = np.full(shape, np.nan, dtype=np.float32)
        rgb = np.zeros((*shape, 3), np.uint8)
        orig = np.zeros(z.size, int)
        z.ravel()[ids] = points['source_depth'][use]
        rgb.reshape(-1, 3)[ids] = points['rgb'][use]
        orig[ids] = points['local_patch_id'][use]
        world, valid, _ = study.freeze_manifest.unproject(z.astype(float), k, e)
        if not np.array_equal(valid, np.sort(ids)):
            raise ValueError('Inconsistent valid pixel set')
        name = data['source_ids'][i]
        labels, record = patches(z, k, rgb, folder, name, original=orig)
        rows.extend(record)
        all_labels.append(labels)
        views.append(dict(id=name, rgb=rgb, depth=z.astype(float), world=world,
                          ids=valid, k=k, e=e))
        print(scene, name, 'patch counts', [r['patches'] for r in record], flush=True)
    for f in data['frames']:
        Image.fromarray(f['rgb']).save(folder/(f['name']+'_ref.png'))
    base = {}
    frozen = study.Store(data)
    mismatch = []
    for mode in MODES:
        for v, choices in zip(views, all_labels):
            v['labels'] = choices[mode]
        order = list(range(len(views)))
        maps, anchors, *_ = study.build_patches.make_pieces(views, .05, order, 'footprint')
        p, obs, cells = study.build_patches.materialize(views, maps, anchors, order)
        if len(p['rgb']) != len(points['rgb']):
            raise ValueError('Lost input points')
        store = study.Store(dict(points=p, obs=obs, pieces=cells, centers=data['centers']))
        for f in data['frames']:
            sel = store.choose(f)[0]['distance']
            im = store.points(f, sel)
            key = f['name']
            if mode == 'A':
                base[key] = im
                old = frozen.points(f, frozen.choose(f)[0]['distance'])
                if not all(np.array_equal(im[q], old[q]) for q in ('valid','rgb')):
                    mismatch.append(key)
            m0, m1 = base[key]['valid'], im['valid']
            common = m0 & m1
            def mae(img):
                return np.abs(img['rgb'][common].astype(float)-f['rgb'][common]).mean() if common.any() else None
            x, y = mae(base[key]), mae(im)
            results.append(dict(scene=scene, target=key, mode=mode, cells=len(anchors),
                                shared=int((cells['candidate_count'] > 1).sum()),
                                selected=int((sel>=0).sum()), coverage_pct=100*m1.mean(),
                                delta_pp=100*(m1.mean()-m0.mean()), common_pct=100*common.mean(),
                                A_mae=x, mode_mae=y, gain_mae=x-y if common.any() else None))
            Image.fromarray(im['rgb']).save(folder/(key+'_'+mode+'.png'))
            Image.fromarray(m1.astype('uint8')*255).save(folder/(key+'_'+mode+'_mask.png'))

    if mismatch:
        raise ValueError('A does not match frozen B4 RGB or coverage: '+str(mismatch))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo', action='store_true')
    parser.add_argument('--results', type=Path)
    parser.add_argument('--images', type=Path)
    scenes = ['corridor','office','pipes','meadow','terrace']
    parser.add_argument('--scenes', nargs='+', choices=scenes, default=['corridor'])
    args = parser.parse_args()
    root = Path(('normal_demo_' if args.demo else 'normal_results_')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    root.mkdir()
    rows, metrics, errors = [], [], {}
    if args.demo:
        demo(root, rows)
    else:
        for scene in dict.fromkeys(args.scenes):
            folder = root/scene
            folder.mkdir()
            try:
                real(scene, folder, args, rows, metrics)
            except Exception as exc:
                errors[scene] = f'{type(exc).__name__}: {exc}'
                print(scene, errors[scene])
    for name, items in [('patches',rows),('render',metrics)]:
        if items:
            with (root/(name+'.csv')).open('w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=list(items[0]))
                w.writeheader()
                w.writerows(items)
    diff = sum(r['original_edge_diff'] or 0 for r in rows)
    status = 'CHECK' if diff or errors else 'OK'
    (root/'run.json').write_text(json.dumps(dict(status=status, errors=errors,
        original_edge_diff=diff, demo=args.demo, requested=[] if args.demo else args.scenes,
        modes=MODES, numpy=np.__version__), indent=2), encoding='utf-8')
    with zipfile.ZipFile(root.with_suffix('.zip'), 'x', zipfile.ZIP_DEFLATED) as z:
        for path in root.rglob('*'):
            if path.is_file():
                z.write(path, path.relative_to(root))
    print(status, root.with_suffix('.zip'))
    return int(status != 'OK')


if __name__ == '__main__':
    raise SystemExit(main())

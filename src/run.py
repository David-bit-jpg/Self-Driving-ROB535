"""python run.py --data MFNET_ROOT --exp rgb --seed 0        trains one experiment and scores it on the test split.
Experiments: rgb | teacher | fitnets | sil | ours | sil_gt. fitnets and ours need the teacher of the same seed."""
import argparse
import contextlib
import io
import json
import os
import random
import time
import cv2
import numpy as np
import torch
from pycocotools import mask as mu
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from data import CLASSES, MFNet, collate
from model import Trainer, build, inputs

DEV = 'cpu' if os.environ.get('TMR_CPU') else 'cuda'
EXP = dict(rgb={}, teacher={}, fitnets=dict(w_feat=1.), sil=dict(w_sil=1.), ours=dict(w_sil=1., w_kd=1.), sil_gt=dict(w_sil=1.))


def rle(m):
    r = mu.encode(np.asfortranarray(m.astype(np.uint8)))
    r['counts'] = r['counts'].decode()
    return r


def coco_gt(ds):
    ims, anns = [], []
    for i in range(len(ds)):
        _, t, _, n = ds[i]
        ims.append(dict(id=i, file_name=n, width=640, height=480))
        for b, l, m in zip(t['boxes'].tolist(), t['labels'].tolist(), t['masks'].numpy()):
            anns.append(dict(id=len(anns) + 1, image_id=i, category_id=l, iscrowd=0, area=int(m.sum()),
                             bbox=[b[0], b[1], b[2] - b[0], b[3] - b[1]], segmentation=rle(m)))
    c = COCO()
    c.dataset = dict(info={}, images=ims, annotations=anns, categories=[dict(id=k, name=v) for k, v in CLASSES.items()])
    c.createIndex()
    return c


@torch.no_grad()
def predict(net, ds, ch):
    net.eval()
    out = []
    for i in range(len(ds)):
        x = ds[i][0].to(DEV)
        r = net(inputs([x], ch))[0]
        for b, l, s, m in zip(r['boxes'].tolist(), r['labels'].tolist(), r['scores'].tolist(), r['masks'].cpu().numpy()):
            out.append(dict(image_id=i, category_id=l, score=s, bbox=[b[0], b[1], b[2] - b[0], b[3] - b[1]], segmentation=rle(m[0] > .5)))
    return out


def score(gt, pred, names):
    groups = dict(all=list(range(len(names))), day=[i for i, n in enumerate(names) if n.endswith('D')],
                  night=[i for i, n in enumerate(names) if n.endswith('N')])
    res = {}
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(pred) if pred else None
        for g, ids in groups.items():
            for kind in ('bbox', 'segm'):
                if not ids or dt is None:
                    res['%s_%s' % (g, kind)] = 0.
                    continue
                e = COCOeval(gt, dt, kind)
                e.params.imgIds = ids
                e.evaluate(); e.accumulate(); e.summarize()
                res['%s_%s' % (g, kind)] = 100 * float(e.stats[0])
                for k, c in ((1, 'AP50'), (2, 'AP75'), (3, 'small')):
                    res['%s_%s_%s' % (g, kind, c)] = 100 * float(e.stats[k])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--exp', required=True, choices=list(EXP))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--bs', type=int, default=4)
    ap.add_argument('--out', default='runs')
    ap.add_argument('--no-pretrain', action='store_true')
    a = ap.parse_args()
    d = os.path.join(a.out, '%s_s%d' % (a.exp, a.seed))
    if os.path.exists(d + '/result.json'):
        raise SystemExit('done already: ' + d)
    os.makedirs(d, exist_ok=True)
    if DEV == 'cuda':
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get('TMR_MEM', .15)))   # share of GPU memory; the user runs Unreal next to it
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    ch = 4 if a.exp == 'teacher' else 3
    net, T = build(ch, not a.no_pretrain).to(DEV), None
    if a.exp in ('fitnets', 'ours'):
        T = build(4, False).to(DEV)
        T.load_state_dict(torch.load(os.path.join(a.out, 'teacher_s%d/model.pth' % a.seed), weights_only=True))
        T.eval().requires_grad_(False)
    tr = Trainer(net, ch, T, **EXP[a.exp]).to(DEV)
    ds = MFNet(a.data, 'train', True, 'gt' if a.exp == 'sil_gt' else 'ir')
    g = torch.Generator()
    g.manual_seed(a.seed)
    dl = torch.utils.data.DataLoader(ds, a.bs, shuffle=True, collate_fn=collate, num_workers=2, generator=g, drop_last=True, persistent_workers=True)
    opt = torch.optim.SGD([p for p in tr.parameters() if p.requires_grad], .005, momentum=.9, weight_decay=1e-4)
    N, it, scaler, t0 = a.epochs * len(dl), 0, torch.amp.GradScaler(enabled=DEV == 'cuda'), time.time()
    log = open(d + '/log.txt', 'w')
    for ep in range(a.epochs):
        tr.train()
        tot = {}
        for x, tg, sil, _ in dl:
            f = min(1., (it + 1) / 200) * (.1 if it > .75 * N else 1.) * (.1 if it > .92 * N else 1.)
            for p in opt.param_groups:
                p['lr'] = .005 * f
            x, sil = [i.to(DEV) for i in x], [s.to(DEV) for s in sil]
            tg = [{k: v.to(DEV) for k, v in t.items()} for t in tg]
            with torch.autocast(DEV, torch.float16, enabled=DEV == 'cuda'):
                loss = tr(x, tg, sil)
            L = sum(loss.values())
            if not torch.isfinite(L) and it > 50:
                raise RuntimeError('loss is not finite: %s' % loss)
            opt.zero_grad(); scaler.scale(L).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(tr.parameters(), 10.)
            scaler.step(opt); scaler.update(); it += 1
            for k, v in loss.items():
                tot[k] = tot.get(k, 0) + v.item() / len(dl)
        msg = 'ep %d %s %.0fs' % (ep, {k: round(v, 3) for k, v in tot.items()}, time.time() - t0)
        print(msg, flush=True); print(msg, file=log, flush=True)
    torch.save(net.state_dict(), d + '/model.pth')          # last epoch, no selection on any split
    res = {}
    for sp in ('val', 'test'):
        e = MFNet(a.data, sp)
        pred = predict(net, e, ch)
        res[sp] = score(coco_gt(e), pred, e.names)
        json.dump(pred, open('%s/pred_%s.json' % (d, sp), 'w'))
    json.dump(res, open(d + '/result.json', 'w'), indent=1)
    print({k: round(v, 2) for k, v in res['test'].items() if k.count('_') == 1})


if __name__ == '__main__':
    main()

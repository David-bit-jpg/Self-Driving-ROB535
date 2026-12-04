"""Day -> night adaptation of a person Mask R-CNN, with IR as a privileged sensor that exists only in the labeled source.

Source: MFNet day training images, RGB + IR + person masks.  Target: MFNet night training images, RGB only, no labels.
Test: MFNet night (and day) test images, RGB only.

Stage 1 (source training).  An RGB Mask R-CNN is trained on the source. IR enters twice:
  a) a silhouette head on FPN P2 learns to predict the IR silhouette of each person from RGB, and the mask head reads
     that predicted silhouette as one extra input channel (thermal-prior mask head);
  b) source images are relit to the colour gain of target night images, and source people cut out with their IR
     silhouette (no mask label) are pasted onto them.
Stage 2 (target relabeling).  The stage-1 network labels the unlabeled target images once.  Its silhouette head, which
  learned from IR what a warm body looks like, checks every pseudo label: a detection whose mask is not "warm" is dropped,
  and its training target becomes the soft average of mask and silhouette, so pixels where they disagree count less.  A plain RGB Mask R-CNN (the student) is trained from COCO on
  source labels + corrected target pseudo labels.  At test time only the student runs, on RGB.

python uda.py --data MFNet --exp E --seed S
  src_rgb   stage 1 without IR (RGB source only)            src_full   stage 1 with a) and b)
  st_rgb    student on pseudo labels of src_rgb, no check   st_full    student on pseudo labels of src_full, with the IR check
  st_full_nocheck   student on pseudo labels of src_full, no check (shows what the check adds)
  src_full_noprior  src_full without the thermal-prior mask head; src_paste / src_sil  stage 1 with only b) / only a)
  src_relight  night relighting of source images without pasting (control for b: what the IR cut-out adds)
  oracle    RGB model trained on day + night labels (upper bound, uses target labels)
"""
import argparse
import json
import os
import random
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pycocotools import mask as mu
from data import MIN_AREA, MFNet, collate, ir_silhouette, load, objects, read_split
from model import Trainer, build, gain_normalize
from run import coco_gt, predict, rle, score

DEV = 'cpu' if os.environ.get('TMR_CPU') else 'cuda'
TAU, WARM, AVG = .7, .3, .5          # fixed before any run: pseudo-label score, minimum warmth, mask threshold
TAU_LOW = .3                         # thermal rescue: fixed at ~half of TAU before the rescue runs, not tuned on any label
STAGE1 = dict(src_rgb={}, src_full=dict(sil=1, paste=1, prior=1), src_full_noprior=dict(sil=1, paste=1),
              src_paste=dict(paste=1), src_relight=dict(relight=1), src_sil=dict(sil=1), oracle=dict(night=1),
              src_gn=dict(gain=1))   # gain: per-image colour gain normalization to the source mean RGB (model.gain_normalize)
STAGE2 = dict(st_rgb=('src_rgb', 0, 0), st_full=('src_full', 1, 1), st_full_nocheck=('src_full', 0, 1),   # stage 1, check, prior
              st_full_rescue=('src_full', 'rescue', 1), st_full_low=('src_full', 'low', 1), st_gn=('src_gn', 0, 0))
# check: 0 keep score >= TAU; 1 also drop cold detections (thermal check); 'rescue' keep score >= TAU, plus detections
# with TAU_LOW <= score < TAU whose mask is warm (thermal rescue); 'low' keep score >= TAU_LOW (control for rescue)


def source_mean(root, names):
    """mean RGB (0..1) of the labeled source images: the reference colour of gain normalization"""
    return (np.mean([load(root, n)[0].reshape(-1, 3).mean(0) for n in names], 0) / 255).tolist()


def tod(names, t):
    return [n for n in names if n.endswith(t)]


class Source(MFNet):
    """Labeled source images. relight=True: half of them get the colour gain of a random target night image
    (only the mean RGB of the unlabeled target is used). paste=True: those relit images also receive the people of
    another source image, cut out with their IR silhouette (no mask label), relit with the same gain.
    The background is a labeled source image, so every person in a training image is labeled.
    (The first version pasted onto target night images; their unlabeled people became negatives and night AP collapsed.)"""

    def __init__(self, root, names, paste=False, backgrounds=(), relight=None):
        self.root, self.train, self.sil, self.paste, self.bg = root, True, 'ir', paste, list(backgrounds)
        self.relight = paste if relight is None else relight
        self.names = [n for n in names if len(objects(root, n, load(root, n)[2])[0])]

    def cutout(self, n):
        rgb, ir, lab = load(self.root, n)
        boxes = objects(self.root, n, lab)[0]
        rgb = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255
        out = []
        for b in boxes:
            m = ir_silhouette(ir, b[None])
            x0, y0, x1, y1 = b.astype(int)
            keep = np.zeros_like(m)
            keep[y0:y1, x0:x1] = m[y0:y1, x0:x1]             # the person's warm pixels inside its box
            if keep.sum() >= MIN_AREA:
                out.append(keep)
        return rgb, out

    def __getitem__(self, i):
        x, t, sil, n = super().__getitem__(i)
        if not (self.relight and torch.rand(1).item() < .5):
            return x, t, sil, n
        ref = torch.from_numpy(load(self.root, self.bg[torch.randint(len(self.bg), (1,)).item()])[0]).float().mean((0, 1)) / 255
        gain = lambda im: (ref / im.mean((1, 2)).clamp(min=1e-3)).clamp(.05, 1.5)[:, None, None]
        rgb = (x[:3] * gain(x[:3])).clamp(0, 1)
        masks = [m.bool() for m in t['masks']]
        sil = sil.clone()
        if self.paste:
            prgb, cut = self.cutout(self.names[torch.randint(len(self.names), (1,)).item()])
            if cut:
                u = torch.from_numpy(np.stack(cut)).bool()
                ua = u.any(0)
                rgb[:, ua] = (prgb * gain(prgb)).clamp(0, 1)[:, ua]
                masks = [m & ~ua for m in masks] + list(u)      # pasted people hide what is behind them
                sil[ua] = 1.
        boxes, keep = [], []
        for m in masks:
            y, xx = np.where(m.numpy())
            if len(y) >= MIN_AREA and np.ptp(xx) > 1 and np.ptp(y) > 1:
                boxes.append([xx.min(), y.min(), xx.max() + 1, y.max() + 1]); keep.append(m)
        if not boxes:
            return x, t, sil, n
        x = torch.cat([rgb, torch.zeros_like(x[3:])])        # the relit image has no IR; no network reads it
        t = dict(boxes=torch.tensor(boxes, dtype=torch.float32), labels=torch.ones(len(boxes), dtype=torch.int64),
                 masks=torch.stack(keep).to(torch.uint8))
        return x, t, sil, n + '_relit'


class Pseudo(torch.utils.data.Dataset):
    """Target images with pseudo labels (the target IR is never read)."""

    def __init__(self, root, labels, soft=None):
        self.root, self.L, self.soft = root, {k: v for k, v in labels.items() if v}, soft or {}

    def __len__(self):
        return len(self.L)

    def __getitem__(self, i):
        n = list(self.L)[i]
        rgb = load(self.root, n)[0]
        masks = np.stack([mu.decode(r) for r in self.L[n]]).astype(np.uint8)
        boxes = []
        hard = masks
        soft = n in self.soft
        if soft:                                  # soft targets: pixels where mask and silhouette disagree count less.
            masks = self.soft[n]                  # uint8 0..255: torchvision resizes masks with .byte(), which would
                                                  # turn a float mask in [0, 1] into zeros; Trainer divides by 255
                                                  # after the resize (see model.Trainer.forward)
        for m in hard:
            y, x = np.where(m)
            boxes.append([x.min(), y.min(), x.max() + 1, y.max() + 1])
        boxes = np.array(boxes, np.float32)
        if torch.rand(1).item() < .5:
            rgb, masks, boxes = rgb[:, ::-1], masks[:, :, ::-1], boxes.copy()
            boxes[:, [0, 2]] = rgb.shape[1] - boxes[:, [2, 0]]
        x = torch.from_numpy(np.concatenate([rgb, np.zeros_like(rgb[:, :, :1])], 2).copy()).permute(2, 0, 1).float() / 255
        x[:3] = (x[:3] * (.7 + .6 * torch.rand(1))).clamp(0, 1)
        t = dict(boxes=torch.from_numpy(boxes), labels=torch.ones(len(boxes), dtype=torch.int64), masks=torch.from_numpy(masks.copy()))
        if soft:
            t['soft'] = torch.ones(1)
        return x, t, torch.zeros(rgb.shape[:2]), n


def train(tr, ds, a, d, per_epoch):
    """Every run sees the same number of images: per_epoch (the size of the source set) per epoch, for every experiment."""
    g = torch.Generator()
    g.manual_seed(a.seed)
    sampler = torch.utils.data.RandomSampler(ds, num_samples=per_epoch, generator=g)
    dl = torch.utils.data.DataLoader(ds, a.bs, sampler=sampler, collate_fn=collate, num_workers=2, generator=g, drop_last=True, persistent_workers=True)
    opt = torch.optim.SGD([p for p in tr.parameters() if p.requires_grad], a.lr, momentum=.9, weight_decay=1e-4)
    N, it, scaler, t0 = a.epochs * len(dl), 0, torch.amp.GradScaler(enabled=DEV == 'cuda'), time.time()
    log = open(d + '/log.txt', 'w')
    for ep in range(a.epochs):
        tr.train()
        tot = {}
        for x, tg, sil, _ in dl:
            f = min(1., (it + 1) / 200) * (.1 if it > .75 * N else 1.) * (.1 if it > .92 * N else 1.)
            for p in opt.param_groups:
                p['lr'] = a.lr * f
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


@torch.no_grad()
def relabel(tr, root, names, check):
    """Pseudo labels for the target images, made once.
    check=True (thermal-checked relabeling): a detection is kept only if its mask is warm on the predicted IR silhouette,
    and its target becomes the soft average of mask and silhouette (stored as uint8 in soft)."""
    net = tr.net.eval()
    out, soft, stat = {}, {}, dict(raw=0, kept=0)
    for n in names:
        x = torch.from_numpy(load(root, n)[0]).permute(2, 0, 1).float().div(255).to(DEV)
        im, _ = net.transform([x])
        feats = net.backbone(im.tensors)
        props, _ = net.rpn(im, feats)
        det, _ = net.roi_heads(feats, props, im.image_sizes)
        r = net.transform.postprocess(det, im.image_sizes, [x.shape[-2:]])[0]
        s = None
        if check in (1, 'rescue'):
            h, w = im.image_sizes[0]
            s = tr.sil_head(feats['0']).float().sigmoid()
            s = F.interpolate(F.interpolate(s, im.tensors.shape[-2:], mode='bilinear')[..., :h, :w], x.shape[-2:], mode='bilinear')[0, 0]
        out[n], sv = [], []
        for b, sc, m in zip(r['boxes'], r['scores'], r['masks'][:, 0]):
            if sc < (TAU_LOW if check in ('rescue', 'low') else TAU):
                continue
            stat['raw'] += 1
            x0, y0, x1, y1 = b.round().int().tolist()
            inside = torch.zeros_like(m, dtype=torch.bool)
            inside[max(0, y0):y1, max(0, x0):x1] = True
            if check == 'rescue' and sc < TAU:      # an uncertain detection is rescued only if it is warm
                body = (m > .5) & inside
                if not body.any() or s[body].mean() < WARM:
                    continue
                stat['rescued'] = stat.get('rescued', 0) + 1
            if check == 1:
                body = (m > .5) & inside
                if not body.any() or s[body].mean() < WARM:
                    continue
                m = (m + s) / 2
            k = ((m > AVG) & inside).cpu().numpy()
            if k.sum() >= MIN_AREA:
                out[n].append(rle(k)); stat['kept'] += 1
                if check == 1:
                    sv.append((m * inside).clamp(0, 1).mul(255).byte().cpu().numpy())
        if sv:
            soft[n] = np.stack(sv)
    return out, soft, stat


def evaluate(net, root, d):
    if not os.path.exists(d + '/trainer.pth'):     # keep the final test-time model so its scores can be re-checked (src/evaluate.py)
        torch.save(net.state_dict(), d + '/model.pth')
    res = {}
    for sp in ('val', 'test'):
        e = MFNet(root, sp)
        pred = predict(net, e, 3)
        res[sp] = score(coco_gt(e), pred, e.names)
        json.dump(pred, open('%s/pred_%s.json' % (d, sp), 'w'))
    return res


def pseudo_quality(root, labels):
    """Diagnostic only, never used for training or selection: pseudo labels scored against the hidden target labels."""
    gt_n = pr_n = hit = 0
    ious = []
    for n, rs in labels.items():
        g = objects(root, n, load(root, n)[2])[2].astype(bool)
        p = np.stack([mu.decode(r) for r in rs]).astype(bool) if rs else np.zeros((0, 480, 640), bool)
        gt_n += len(g); pr_n += len(p)
        if len(g) and len(p):
            I = (p[:, None] & g[None]).sum((2, 3)) / np.maximum(1, (p[:, None] | g[None]).sum((2, 3)))
            best = I.max(1)
            hit += (best >= .5).sum(); ious += best[best >= .5].tolist()
    return dict(target_people=int(gt_n), pseudo=int(pr_n), precision50=hit / max(1, pr_n), recall50=hit / max(1, gt_n),
                mask_iou_of_hits=float(np.mean(ious)) if ious else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--exp', required=True, choices=list(STAGE1) + list(STAGE2))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--bs', type=int, default=2)          # 15% of the GPU (3.6 GB) does not fit 4 images
    ap.add_argument('--lr', type=float, default=.0025)    # linear scaling of 0.005 at batch 4
    ap.add_argument('--out', default='runs_uda')
    a = ap.parse_args()
    d = os.path.join(a.out, '%s_s%d' % (a.exp, a.seed))
    if os.path.exists(d + '/result.json'):
        raise SystemExit('done already: ' + d)
    os.makedirs(d, exist_ok=True)
    if DEV == 'cuda':
        os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get('TMR_MEM', .15)))
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    tr_names = read_split(a.data, 'train')
    src, tgt = tod(tr_names, 'D'), tod(tr_names, 'N')
    info = {}
    n_src = len(Source(a.data, src))             # images per epoch, the same for every experiment
    if a.exp in STAGE1:
        c = STAGE1[a.exp]
        net = build(3, prior=bool(c.get('prior')))
        if c.get('gain'):
            gain_normalize(net, source_mean(a.data, src))
        tr = Trainer(net, 3, w_sil=float(c.get('sil', 0))).to(DEV)
        ds = Source(a.data, src + (tgt if c.get('night') else []), bool(c.get('paste')), tgt, bool(c.get('paste') or c.get('relight')))
        train(tr, ds, a, d, n_src)
        torch.save(tr.state_dict(), d + '/trainer.pth')
    else:
        s1, check, prior = STAGE2[a.exp]
        p1 = os.path.join(a.out, '%s_s%d' % (s1, a.seed))
        gain = source_mean(a.data, src) if STAGE1[s1].get('gain') else None
        n1 = build(3, False, bool(prior))
        if gain:
            gain_normalize(n1, gain)
        t1 = Trainer(n1, 3, w_sil=1.).to(DEV)
        missing = t1.load_state_dict(torch.load(p1 + '/trainer.pth', weights_only=True), strict=False)
        assert not missing.unexpected_keys and (check not in (1, 'rescue') or not missing.missing_keys), missing
        labels, soft, info = relabel(t1, a.data, tgt, check)
        json.dump(labels, open(d + '/pseudo.json', 'w'))
        np.savez_compressed(d + '/pseudo_soft.npz', **soft)
        info.update(pseudo_quality(a.data, labels))
        print('pseudo labels', info, flush=True)
        del t1
        n2 = build(3)
        if gain:
            gain_normalize(n2, gain)                 # the student sees the same normalization at train and test time
        tr = Trainer(n2, 3).to(DEV)
        ds = torch.utils.data.ConcatDataset([Source(a.data, src), Pseudo(a.data, labels, soft)])
        train(tr, ds, a, d, n_src)
    res = evaluate(tr.net, a.data, d)
    res['pseudo'] = info
    json.dump(res, open(d + '/result.json', 'w'), indent=1)
    print({k: round(v, 2) for k, v in res['test'].items() if k.count('_') == 1})


if __name__ == '__main__':
    main()

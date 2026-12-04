"""python check_figs.py MFNET_ROOT OUT_DIR      figures that check the data and the idea before any training (CPU only)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import os
import sys
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data import MFNet, instances, ir_silhouette, load, objects, polygons, read_split
from model import build

R, O = sys.argv[1:3]
os.makedirs(O, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 10})
ALL = dict(car=1, person=2, bike=3)


def comps_all(lab, c):
    """connected components of one MFNet class, as in the first version"""
    n, comp = cv2.connectedComponents((lab == c).astype(np.uint8), connectivity=8)
    out = []
    for k in range(1, n):
        m = comp == k
        y, x = np.where(m)
        if len(y) >= 60:
            out.append((m, [x.min(), y.min(), x.max() + 1, y.max() + 1]))
    return out


# 1. Is each class warmer than the rest of its box in IR? (training split, label masks)
st = {k: {'D': [], 'N': []} for k in ALL}
for n in read_split(R, 'train'):
    rgb, ir, lab = load(R, n)
    for k, c in ALL.items():
        for m, b in comps_all(lab, c):
            w = np.s_[b[1]:b[3], b[0]:b[2]]
            g = m[w]
            if (~g).sum() < 20:
                continue
            S = ir_silhouette(ir, np.array([b], np.float32))[w] > 0
            st[k][n[-1]].append((ir[w][g].mean() > ir[w][~g].mean(), (S & g).sum() / max(1, (S | g).sum())))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for j, (t, idx, yl) in enumerate((('Object warmer than the rest of its box', 0, '% of objects'),
                                  ('IR silhouette vs label mask', 1, 'mean IoU'))):
    for i, (tod, col) in enumerate((('D', '#d9a441'), ('N', '#28306b'))):
        v = [np.mean([x[idx] for x in st[k][tod]]) * (100 if idx == 0 else 1) for k in ALL]
        bars = ax[j].bar(np.arange(3) + .38 * i - .19, v, .36, color=col, label='day' if tod == 'D' else 'night')
        ax[j].bar_label(bars, fmt='%.0f' if idx == 0 else '%.2f', fontsize=8)
    ax[j].set_xticks(range(3), list(ALL)); ax[j].set_title(t); ax[j].set_ylabel(yl)
    ax[j].spines[['top', 'right']].set_visible(False)
ax[0].set_ylim(0, 110); ax[1].set_ylim(0, .75); ax[0].legend(frameon=False)
fig.suptitle('Training split: only people are reliably hot in thermal IR', fontweight='bold')
fig.tight_layout(); fig.savefig(O + '/1_why_person.png', dpi=130); plt.close(fig)
print({k: {t: len(v) for t, v in d.items()} for k, d in st.items()})

# 2. Person silhouettes on training images: what the student is asked to predict
tr = MFNet(R, 'train', True)
night = [n for n in tr.names if n[-1] == 'N']
day = [n for n in tr.names if n[-1] == 'D']
pick = [night[k] for k in np.linspace(10, len(night) - 10, 4).astype(int)] + [day[k] for k in np.linspace(20, len(day) - 20, 2).astype(int)]
fig, ax = plt.subplots(len(pick), 4, figsize=(13, 2.55 * len(pick)))
for r, n in enumerate(pick):
    rgb, ir, lab = load(R, n)
    b, _, m = objects(R, n, lab)
    S = ir_silhouette(ir, b) > 0
    G = m.max(0) > 0 if len(m) else np.zeros_like(S)
    ov = np.full(S.shape + (3,), .12)
    ov[S & G], ov[S & ~G], ov[~S & G] = (.2, .8, .3), (.9, .3, .2), (.3, .5, 1.)
    iou = (S & G).sum() / max(1, (S | G).sum())
    for c, (t, im) in enumerate((('RGB (as the camera sees it)', rgb), ('thermal IR', ir), ('IR silhouette: training target', S),
                                 ('green both, red IR only, blue label only (IoU %.2f)' % iou, ov))):
        ax[r, c].imshow(im, cmap='gray'); ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
        ax[r, c].set_title(t if r == 0 or c == 3 else '', fontsize=9)
    ax[r, 0].set_ylabel('%s  %s' % (n, 'night' if n[-1] == 'N' else 'day'), fontsize=9)
fig.tight_layout(); fig.savefig(O + '/2_person_silhouettes.png', dpi=95); plt.close(fig)

# 3. Official polygons split people who touch; connected components merge them
best = []
for n in tr.names:
    if n not in polygons(R):
        continue
    lab = load(R, n)[2]
    a, b = len(instances(lab)[1]), len(objects(R, n, lab)[1])
    best.append((b - a, n))
best.sort(reverse=True)
sel = [n for _, n in best[:3]]
fig, ax = plt.subplots(len(sel), 3, figsize=(12, 3 * len(sel)))
cm = plt.get_cmap('tab20')


def paint(rgb, ms):
    o = rgb / 255. * .45
    for k, q in enumerate(ms):
        o[q > 0] = .3 * o[q > 0] + .7 * np.array(cm(k % 20)[:3])
    return o


for r, n in enumerate(sel):
    rgb, ir, lab = load(R, n)
    c1, c2 = instances(lab)[2], objects(R, n, lab)[2]
    for c, (t, im) in enumerate((('RGB ' + n, rgb), ('connected components: %d people' % len(c1), paint(rgb, c1)),
                                 ('official polygons: %d people' % len(c2), paint(rgb, c2)))):
        ax[r, c].imshow(im); ax[r, c].axis('off'); ax[r, c].set_title(t)
fig.suptitle('Instances: one colour per person', fontweight='bold')
fig.tight_layout(); fig.savefig(O + '/3_polygons_vs_components.png', dpi=95); plt.close(fig)
d = np.array([x for x, _ in best])
print('polygon images', len(d), 'more people', (d > 0).sum(), 'fewer', (d < 0).sum(), 'total extra', d.sum())

# 4. The untrained starting point (COCO person head, RGB only) on night validation images
net = build(3).eval()
va = MFNet(R, 'val')
nv = [i for i, n in enumerate(va.names) if n[-1] == 'N' and len(va[i][1]['labels'])]
pick = [nv[k] for k in np.linspace(5, len(nv) - 5, 4).astype(int)]
fig, ax = plt.subplots(2, 4, figsize=(15, 6))
for c, i in enumerate(pick):
    x, t, _, n = va[i]
    with torch.no_grad():
        o = net([x[:3]])[0]
    rgb = (x[:3].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    show = np.clip(rgb.astype(float) * 3, 0, 255).astype(np.uint8)
    for r, (im, bx, col, tt) in enumerate(((show, t['boxes'], 'lime', 'ground truth: %d people' % len(t['boxes'])),
                                           (show, o['boxes'][o['scores'] > .5], 'red', 'COCO model before training: %d found' % int((o['scores'] > .5).sum())))):
        ax[r, c].imshow(im); ax[r, c].axis('off'); ax[r, c].set_title(('%s (brightened 3x)\n' % n if r == 0 else '') + tt)
        for b in bx.tolist():
            ax[r, c].add_patch(plt.Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False, ec=col, lw=1.5))
fig.tight_layout(); fig.savefig(O + '/4_coco_start_night.png', dpi=95); plt.close(fig)

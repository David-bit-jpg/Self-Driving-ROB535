"""python report.py --data MFNET_ROOT      table (mean and std over seeds), bar chart and night examples from runs/."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import argparse
import glob
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pycocotools import mask as mu
from data import MFNet, ir_silhouette, load, objects

NAMES = dict(rgb='RGB Mask R-CNN', fitnets='FitNets', sil='+ IR silhouette', ours='+ IR silhouette + mask KD',
             sil_gt='+ label silhouette (control)', teacher='RGB+IR teacher')
COL = ['day_bbox', 'day_segm', 'night_bbox', 'night_segm', 'night_segm_AP50', 'night_segm_AP75', 'night_segm_small']
ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--out', default='runs')
a = ap.parse_args()
R = {}
for p in glob.glob(a.out + '/*/result.json'):
    e, s = os.path.basename(os.path.dirname(p)).rsplit('_s', 1)
    R.setdefault(e, {})[int(s)] = json.load(open(p))['test']
val = lambda e, c: np.array([r[c] for _, r in sorted(R[e].items()) if r.get(c) is not None], float)
lines = ['| Model | seeds | ' + ' | '.join(COL) + ' |', '|---|---|' + '---|' * len(COL)]
for e in [e for e in NAMES if e in R]:
    lines.append('| %s | %d | ' % (NAMES[e], len(R[e])) + ' | '.join(
        '%.1f ± %.1f' % (v.mean(), v.std(ddof=1)) if len(v) > 1 else ('%.1f' % v[0] if len(v) else '-') for v in (val(e, c) for c in COL)) + ' |')
if 'rgb' in R:
    lines += ['', 'Paired change of night mask AP over the RGB model, same seed:']
    for e in [e for e in NAMES if e in R and e != 'rgb']:
        k = sorted(set(R[e]) & set(R['rgb']))
        lines.append('- %s: %s' % (NAMES[e], ', '.join('%+.1f' % (R[e][s]['night_segm'] - R['rgb'][s]['night_segm']) for s in k)))
open(a.out + '/table.md', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
E = [e for e in NAMES if e in R]
fig, ax = plt.subplots(figsize=(9, 4))
for j, (g, c) in enumerate((('day', 'goldenrod'), ('night', 'midnightblue'))):
    v = [val(e, g + '_segm') for e in E]
    ax.bar(np.arange(len(E)) + .4 * j - .2, [x.mean() for x in v], .38, yerr=[x.std(ddof=1) if len(x) > 1 else 0 for x in v], color=c, label=g, capsize=3)
ax.set_xticks(range(len(E)), [NAMES[e] for e in E], rotation=15, ha='right', fontsize=8)
ax.set_ylabel('mask AP (%)'); ax.legend(); fig.tight_layout(); fig.savefig(a.out + '/ap.png', dpi=160)

# Night examples: the first seed, images spread evenly over the night split (not chosen by the score)
ds = MFNet(a.data, 'test')
night = [i for i, n in enumerate(ds.names) if n.endswith('N') and len(objects(a.data, n, load(a.data, n)[2])[0])]
pick = [night[k] for k in np.linspace(0, len(night) - 1, min(4, len(night))).astype(int)] if night else []
show = [e for e in ('rgb', 'ours') if e in R]
P = {e: json.load(open('%s/%s_s%d/pred_test.json' % (a.out, e, min(R[e])))) for e in show}
if pick:
    fig, ax = plt.subplots(len(pick), 3 + len(show), figsize=(3.2 * (3 + len(show)), 2.5 * len(pick)), squeeze=False)
    for r, i in enumerate(pick):
        rgb, ir, lab = load(a.data, ds.names[i])
        b, _, m = objects(a.data, ds.names[i], lab)
        def overlay(ms):
            o = rgb / 255.
            for k, q in enumerate(ms):
                q = q.astype(bool)
                o[q] = .45 * o[q] + .55 * np.array(plt.cm.tab10(k % 10)[:3])
            return o
        pics = [('RGB', rgb), ('IR', ir), ('ground truth', overlay(m))]
        pics += [(NAMES[e], overlay([mu.decode(p['segmentation']) for p in P[e] if p['image_id'] == i and p['score'] > .5])) for e in show]
        for c, (t, im) in enumerate(pics):
            ax[r, c].imshow(im, cmap='gray'); ax[r, c].axis('off'); ax[r, c].set_title(t if r == 0 else '', fontsize=9)
    fig.tight_layout(); fig.savefig(a.out + '/night_examples.png', dpi=130)
    # What the student learns to predict
    n = [x for x in MFNet(a.data, 'train', True).names if x.endswith('N')]
    n = [n[k] for k in np.linspace(0, len(n) - 1, min(3, len(n))).astype(int)]
    fig, ax = plt.subplots(max(1, len(n)), 4, figsize=(13, 2.6 * max(1, len(n))), squeeze=False)
    for r, x in enumerate(n):
        rgb, ir, lab = load(a.data, x)
        b, l, m = objects(a.data, x, lab)
        for c, (t, im) in enumerate((('RGB', rgb), ('IR', ir), ('IR silhouette (training target)', ir_silhouette(ir, b)), ('label mask', m.max(0)))):
            ax[r, c].imshow(im, cmap='gray'); ax[r, c].axis('off'); ax[r, c].set_title(t if r == 0 else '', fontsize=9)
    fig.tight_layout(); fig.savefig(a.out + '/silhouettes.png', dpi=130)

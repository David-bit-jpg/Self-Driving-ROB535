"""Who does each model find, by how visible the person is in the night RGB image?

Visibility of a person = |mean luminance inside the mask - mean luminance of a 6-pixel ring around it| in grey levels
(0..255), on the raw RGB (no brightening); other people are left out of the ring. Fixed before looking at any result.
Test people are split into three equal-size groups (terciles) by this number; no threshold is chosen.
Recall: a test person counts as found if a predicted mask with score >= 0.5 overlaps it with mask IoU >= 0.5.
Also: the same number for the IR-teacher pseudo labels on the night training images (no label used), and its Otsu cut,
which experiment st_irlabel_vis uses.

python analysis/visibility.py DATA_ROOT RUNS_DIR
"""
import json
import os
import sys
import numpy as np
from scipy import ndimage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pycocotools import mask as mu
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from data import load, objects, read_split

R, RUNS = sys.argv[1], sys.argv[2]
O = 'figures/poster'
RING = 6


def visibility(rgb, masks):
    y = rgb.astype(float) @ np.array([.299, .587, .114])
    allp = np.any(masks, 0) if len(masks) else np.zeros(y.shape, bool)
    out = []
    for m in masks:
        ring = ndimage.binary_dilation(m, iterations=RING) & ~allp
        out.append(abs(y[m].mean() - y[ring].mean()) if ring.any() and m.any() else 0.)
    return out


def otsu(v, bins=256):
    h, e = np.histogram(v, bins)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h); w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1); m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return float(c[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


names = read_split(R, 'test')
night = [(i, n) for i, n in enumerate(names) if n.endswith('N')]
people = []                                   # (image index, mask, visibility)
for i, n in night:
    rgb, ir, lab = load(R, n)
    G = objects(R, n, lab)[2].astype(bool)
    for g, v in zip(G, visibility(rgb, G)):
        people.append((i, g, v))
vis = np.array([p[2] for p in people])
edges = np.quantile(vis, [1 / 3, 2 / 3])
grp = np.digitize(vis, edges)                # 0 low, 1 mid, 2 high

MODELS = [('src_rgb', 'Day RGB only (baseline)'), ('st_single_plain', 'Best without night IR'), ('st_irlabel', 'IR teacher labels night (ours)')]
rec = {}
for e, _ in MODELS:
    rec[e] = []
    for s in (0, 1, 2):
        P = json.load(open(os.path.join(RUNS, '%s_s%d/pred_test.json' % (e, s))))
        by = {}
        for r in P:
            if r['score'] >= .5:
                by.setdefault(r['image_id'], []).append(mu.decode(r['segmentation']).astype(bool))
        hit = np.array([any((m & g).sum() / max(1, (m | g).sum()) >= .5 for m in by.get(i, [])) for i, g, _ in people])
        rec[e].append([hit[grp == k].mean() for k in range(3)])
    rec[e] = np.array(rec[e])                 # [seed, group]

# pseudo labels on the night training images: how visible are they in RGB?
pl = json.load(open(os.path.join(RUNS, 'pseudo_st_irlabel.json')))
pv = []
for n, L in pl.items():
    if L:
        rgb = load(R, n)[0]
        pv += visibility(rgb, np.stack([mu.decode(x).astype(bool) for x in L]))
pv = np.array(pv)
cut = otsu(pv)

res = dict(ring=RING, test_people=len(people), tercile_edges=edges.tolist(),
           group_sizes=[int((grp == k).sum()) for k in range(3)],
           recall={e: {'mean': rec[e].mean(0).tolist(), 'per_seed': rec[e].tolist()} for e, _ in MODELS},
           pseudo_labels=len(pv), pseudo_otsu_cut=cut, pseudo_below_cut=int((pv < cut).sum()),
           pseudo_by_test_tercile=[int(((np.digitize(pv, edges)) == k).sum()) for k in range(3)])
json.dump(res, open('results/visibility.json', 'w'), indent=1)
print(json.dumps(res, indent=1))

C = {'src_rgb': '#b9b8b2', 'st_single_plain': '#2a78d6', 'st_irlabel': '#eb6834'}   # the colours of p1_main_result
fig, a = plt.subplots(figsize=(7.4, 4.9))   # poster: right half of the results column, next to p1 (same height)
lab = ['hard to see\n(contrast < %.0f)' % edges[0], 'medium', 'easy to see\n(> %.0f)' % edges[1]]
for j, (e, nm) in enumerate(MODELS):
    m, sd = rec[e].mean(0) * 100, rec[e].std(0, ddof=1) * 100
    x = np.arange(3) + (j - 1) * .28
    a.bar(x, m, .26, color=C[e], label=nm, zorder=2)
    a.errorbar(x, m, sd, fmt='none', ecolor='#333333', capsize=2, lw=1, zorder=3)
    for xx, mm, ss in zip(x, m, sd):
        a.text(xx, mm + ss + 1.5, '%.0f' % mm, ha='center', fontsize=13, fontweight='bold' if e == 'st_irlabel' else 'normal')
a.set_xticks(range(3), lab, fontsize=13.5)
a.tick_params(axis='y', labelsize=13)
a.set_ylabel('people found (%)', fontsize=14)
a.set_ylim(0, 75)
a.set_title('People found, by visibility in night RGB', loc='left', fontsize=16, fontweight='bold')
a.yaxis.grid(True, color='#e4e3df', lw=.8); a.set_axisbelow(True)
for sp in ('top', 'right'):
    a.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig(O + '/p6_visibility.png', dpi=200); plt.close(fig)

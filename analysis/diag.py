"""python diag.py MFNET_ROOT     why pseudo labelling at night succeeds or fails (diagnostic only, CPU).
Uses the hidden labels of the night TRAINING images to analyse, never to choose anything; the test split is not used.
Teachers: src_full seed 0 (IR group, has the silhouette head) and src_relight seed 0 (RGB group)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import json
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data import load, objects, read_split
from model import Trainer, build
import uda

torch.set_num_threads(4)
R = sys.argv[1]
O = 'figures_uda'
os.makedirs(O, exist_ok=True)
names = uda.tod(read_split(R, 'train'), 'N')


def teacher(run, prior):
    t = Trainer(build(3, False, prior), 3, w_sil=1. if prior else 0.)
    t.load_state_dict(torch.load('runs_uda/%s_s0/trainer.pth' % run, weights_only=True, map_location='cpu'), strict=False)
    return t.eval()


T = dict(ir=teacher('src_full', True), rgb=teacher('src_relight', False))
gt_rows, det_rows = [], []        # per person: area, brightness, best score per teacher; per IR detection: score, TP, warmth
with torch.no_grad():
    for k, n in enumerate(names):
        rgb, ir, lab = load(R, n)
        _, _, G = objects(R, n, lab)
        G = G.astype(bool)
        x = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255
        best = {}
        for key, t in T.items():
            net = t.net
            im, _ = net.transform([x])
            feats = net.backbone(im.tensors)
            props, _ = net.rpn(im, feats)
            det, _ = net.roi_heads(feats, props, im.image_sizes)
            r = net.transform.postprocess(det, im.image_sizes, [x.shape[-2:]])[0]
            M = (r['masks'][:, 0] > .5).numpy()
            S = r['scores'].numpy()
            I = (M[:, None] & G[None]).sum((2, 3)) / np.maximum(1, (M[:, None] | G[None]).sum((2, 3))) if len(M) and len(G) else np.zeros((len(M), len(G)))
            best[key] = np.array([S[I[:, j] >= .5].max() if (I[:, j] >= .5).any() else 0. for j in range(len(G))])
            if key == 'ir':
                h, w = im.image_sizes[0]
                s = t.sil_head(feats['0']).sigmoid()
                s = F.interpolate(F.interpolate(s, im.tensors.shape[-2:], mode='bilinear')[..., :h, :w], x.shape[-2:], mode='bilinear')[0, 0].numpy()
                for i in range(len(M)):
                    if S[i] >= .3 and M[i].any():
                        det_rows.append((float(S[i]), bool(len(G) and I[i].max() >= .5), float(s[M[i]].mean())))
        gray = rgb.mean(2)
        for j in range(len(G)):
            gt_rows.append((int(G[j].sum()), float(gray[G[j]].mean()), float(best['ir'][j]), float(best['rgb'][j])))
        if k % 50 == 0:
            print(k, len(names), flush=True)

g = np.array(gt_rows); d = np.array(det_rows)
area, bright, s_ir, s_rgb = g.T
out = {}
th = np.array([.05, .1, .2, .3, .5, .7, .9])
out['recall_vs_threshold'] = {'ir': [float((s_ir >= t).mean()) for t in th], 'rgb': [float((s_rgb >= t).mean()) for t in th],
                              'union': [float((np.maximum(s_ir, s_rgb) >= t).mean()) for t in th], 'thresholds': th.tolist()}
ab = [0, 300, 800, 2000, 1e9]
out['area_bins'] = ab[:-1]
out['recall_by_area_at_0.7'] = [float((s_ir[(area >= a) & (area < b)] >= .7).mean()) for a, b in zip(ab, ab[1:])]
out['recall_by_area_any'] = [float((s_ir[(area >= a) & (area < b)] >= .05).mean()) for a, b in zip(ab, ab[1:])]
out['people_by_area'] = [int(((area >= a) & (area < b)).sum()) for a, b in zip(ab, ab[1:])]
q = np.quantile(bright, [0, 1 / 3, 2 / 3, 1])
out['brightness_tertiles'] = q.tolist()
out['recall_by_brightness_at_0.7'] = [float((s_ir[(bright >= a) & (bright <= b)] >= .7).mean()) for a, b in zip(q, q[1:])]
both = (s_ir >= .5) & (s_rgb >= .5); either = (s_ir >= .5) | (s_rgb >= .5)
out['found_at_0.5'] = dict(ir=float((s_ir >= .5).mean()), rgb=float((s_rgb >= .5).mean()), both=float(both.mean()), either=float(either.mean()))
tp, fp = d[d[:, 1] == 1, 2], d[d[:, 1] == 0, 2]
auc = float((tp[:, None] > fp[None]).mean() + .5 * (tp[:, None] == fp[None]).mean()) if len(tp) and len(fp) else None
out['silhouette_warmth'] = dict(tp_mean=float(tp.mean()), fp_mean=float(fp.mean()), auc=auc, n_tp=int(len(tp)), n_fp=int(len(fp)),
                                tp_warm=float((tp >= uda.WARM).mean()), fp_warm=float((fp >= uda.WARM).mean()))
out['people'] = int(len(g))
json.dump(out, open(O + '/diag.json', 'w'), indent=1)
print(json.dumps(out, indent=1))

fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
for key, c in (('ir', '#1b9e77'), ('rgb', '#7570b3'), ('union', '#444444')):
    ax[0].plot(th, out['recall_vs_threshold'][key], 'o-', color=c, label={'ir': 'IR-taught teacher', 'rgb': 'RGB teacher', 'union': 'either teacher'}[key])
ax[0].axvline(.7, color='grey', ls=':'); ax[0].set_xlabel('score threshold'); ax[0].set_ylabel('recall of night people'); ax[0].legend(frameon=False, fontsize=8)
ax[0].set_title('a) lowering the threshold barely helps')
lab_a = ['<300', '300-800', '800-2000', '>2000']
xx = np.arange(4)
ax[1].bar(xx - .2, out['recall_by_area_any'], .4, color='#bbbbbb', label='found at any score')
ax[1].bar(xx + .2, out['recall_by_area_at_0.7'], .4, color='#1b9e77', label='score >= 0.7')
for i, nn in enumerate(out['people_by_area']):
    ax[1].text(i, 1.02, 'n=%d' % nn, ha='center', fontsize=8)
ax[1].set_xticks(xx, lab_a); ax[1].set_xlabel('person mask area (pixels)'); ax[1].set_ylim(0, 1.12); ax[1].legend(frameon=False, fontsize=8)
ax[1].set_title('b) small people are invisible')
ax[2].bar(range(3), out['recall_by_brightness_at_0.7'], color='#d95f02')
ax[2].set_xticks(range(3), ['darkest third', 'middle', 'brightest third']); ax[2].set_ylabel('recall at 0.7')
ax[2].set_title('c) recall by brightness of the person')
ax[3].hist(fp, bins=20, range=(0, 1), alpha=.6, color='#e7298a', label='false detections', density=True)
ax[3].hist(tp, bins=20, range=(0, 1), alpha=.6, color='#1b9e77', label='true detections', density=True)
ax[3].axvline(uda.WARM, color='k', ls=':')
ax[3].set_xlabel('mean predicted silhouette under the mask'); ax[3].legend(frameon=False, fontsize=8)
ax[3].set_title('d) warmth separates true/false? AUC %.2f' % auc)
for a in ax:
    a.spines[['top', 'right']].set_visible(False)
fig.suptitle('Night training images, hidden labels used for diagnosis only (%d people)' % len(g), fontweight='bold')
fig.tight_layout(); fig.savefig(O + '/4_why.png', dpi=120)

"""python uda_report.py MFNET_ROOT      table + figures for the day -> night runs in runs_uda/ (CPU only, reads saved results)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import collections
import glob
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pycocotools import mask as mu
from data import load, objects, read_split

R = sys.argv[1]
O = 'figures_uda'
os.makedirs(O, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 10})

ROWS = [  # (run name, description, group)
    ('src_rgb', 'Stage 1, RGB only', 'stage 1'),
    ('src_sil', '+ IR silhouette head', 'stage 1'),
    ('src_relight', '+ night relighting (no IR)', 'stage 1'),
    ('src_paste', '+ relighting + IR cut-out paste', 'stage 1'),
    ('src_full_noprior', '+ silhouette head + paste', 'stage 1'),
    ('src_full', 'Stage 1 full (+ thermal-prior mask head)', 'stage 1'),
    ('st_rgb', 'Stage 2 student, labels from RGB stage 1', 'stage 2'),
    ('st_full_nocheck', 'Stage 2 student, labels from full stage 1', 'stage 2'),
    ('st_full', 'Stage 2 student, + thermal check + soft masks', 'stage 2'),
    ('st_full_low', 'Stage 2 student, score >= 0.3 (control)', 'stage 2'),
    ('st_full_rescue', 'Stage 2 student, + thermal rescue 0.3-0.7', 'stage 2'),
    ('src_gn', 'Stage 1, gain normalization', 'stage 1'),
    ('st_gn', 'Stage 2 student, gain normalization', 'stage 2'),
    ('st_single', 'Voting control: 1 teacher, score >= 0.5, relit student', 'voting'),
    ('st_ens_rgb', 'Vote of RGB teachers (3 seeds x mirror)', 'voting'),
    ('st_ens_ir', 'Vote of IR-taught teachers (3 seeds x mirror)', 'voting'),
    ('st_ens_both', 'Vote of both groups (12 voters)', 'voting'),
    ('st_ens_agree', 'Both groups + agreement check', 'voting'),
    ('st_single_t7', 'Control: relit teacher, score >= 0.7', 'voting'),
    ('st_single_plain', 'Relit teacher, 0.5, plain student (best, no night IR)', 'voting'),
    ('src_irkd', 'Stage 1 + IR feature distillation (whole image)', 'IR distill'),
    ('src_irkd_fg', 'Stage 1 + IR feature distillation (people weighted)', 'IR distill'),
    ('src_irkd_roi', 'Stage 1 + IR distillation at labeled boxes', 'IR distill'),
    ('st_irkd', 'Stage 2 from IR-distilled teacher (whole image)', 'IR distill'),
    ('st_irkd_fg', 'Stage 2 from IR-distilled teacher (people weighted)', 'IR distill'),
    ('st_irkd_roi', 'Stage 2 from IR-distilled teacher (boxes)', 'IR distill'),
    ('st_irlabel_band', 'B: IR teacher labels night IR, score >= 0.85 + ignore band, RGB student', 'setting B'),
    ('st_irlabel_t85', 'B: IR teacher labels night IR, score >= 0.85 (day-val F1 rule), RGB student', 'setting B'),
    ('st_irlabel_band05', 'Extension: score >= 0.5 + ignore band', 'setting B'),
    ('st_irlabel_r2', 'Extension: second round (IR teacher retrained on its night labels)', 'setting B'),
    ('st_irlabel_w', 'Extension: pseudo labels weighted by teacher score', 'setting B'),
    ('st_fuselabel', 'Extension: RGB+IR fusion teacher labels the night', 'setting B'),
    ('st_irlabel', 'B (main): IR teacher labels night IR, score >= 0.5 (default cut), RGB student', 'setting B'),
    ('st_irunion', 'B: IR labels + RGB teacher labels', 'setting B'),
    ('st_irlabel_kd', 'B: IR labels + night-pair feature distillation', 'setting B'),
    ('st_irvote', 'B: vote of 3 IR teachers x mirror', 'setting B'),
    ('oracle', 'Upper bound: trained with night labels', 'bound'),
]
res = collections.defaultdict(dict)
for f in glob.glob('runs_uda/*/result.json'):
    e, s = os.path.basename(os.path.dirname(f)).rsplit('_s', 1)
    res[e][int(s)] = json.load(open(f))


def stat(e, k):
    v = [r['test'][k] for r in res[e].values()]
    return np.mean(v), (np.std(v, ddof=1) if len(v) > 1 else float('nan')), v


lines = ['| Setting | seeds | night mask AP | night box AP | day mask AP | pseudo labels | precision | recall |', '|' + '---|' * 8]
for e, desc, _ in ROWS:
    if e not in res:
        continue
    cells = []
    for k in ('night_segm', 'night_bbox', 'day_segm'):
        m, sd, v = stat(e, k)
        cells.append('%.1f' % m + ('' if np.isnan(sd) else ' ± %.1f' % sd))
    p = [r['pseudo'] for r in res[e].values() if r.get('pseudo')]
    pq = ['%d' % np.mean([q['pseudo'] for q in p]), '%.2f' % np.mean([q['precision50'] for q in p]),
          '%.2f' % np.mean([q['recall50'] for q in p])] if p else ['', '', '']
    lines.append('| %s | %d | %s |' % (desc, len(res[e]), ' | '.join(cells + pq)))
# paired differences on the night mask AP, same seed
pairs = [('st_irlabel_band05', 'st_irlabel'), ('st_irlabel_r2', 'st_irlabel'), ('st_irlabel_w', 'st_irlabel'), ('st_fuselabel', 'st_irlabel'), ('st_irlabel_band', 'src_rgb'), ('st_irlabel_band', 'st_single_plain'), ('st_irlabel_band', 'st_irlabel_t85'), ('st_irlabel_band', 'st_irlabel'), ('st_irlabel_t85', 'src_rgb'), ('st_irlabel_t85', 'st_single_plain'), ('st_irlabel_t85', 'st_irlabel'), ('st_irlabel', 'st_single_plain'), ('st_irlabel', 'src_rgb'), ('st_irunion', 'st_irlabel'), ('st_irlabel_kd', 'st_irlabel'), ('st_irvote', 'st_irlabel'),
         ('st_single_plain', 'st_rgb'), ('st_single', 'st_single_t7'), ('st_single_t7', 'st_rgb'), ('st_single_plain', 'st_single'), ('src_irkd', 'src_relight'), ('src_irkd_fg', 'src_relight'), ('src_irkd_roi', 'src_relight'), ('st_ens_both', 'st_rgb'), ('st_ens_both', 'st_single'), ('st_ens_agree', 'st_ens_both'), ('st_ens_both', 'st_ens_rgb'), ('st_full_rescue', 'st_full_low'), ('st_gn', 'st_rgb'), ('st_rgb', 'src_rgb'), ('src_full', 'src_rgb'), ('st_full', 'st_rgb'), ('st_full', 'st_full_nocheck'), ('st_full_nocheck', 'st_rgb')]
lines += ['', '| Paired difference (same seed), night mask AP | seeds | mean | per seed |', '|---|---|---|---|']
for a, b in pairs:
    s = sorted(set(res.get(a, {})) & set(res.get(b, {})))
    if s:
        d = [res[a][k]['test']['night_segm'] - res[b][k]['test']['night_segm'] for k in s]
        lines.append('| %s − %s | %d | %+.2f | %s |' % (a, b, len(s), np.mean(d), ', '.join('%+.1f' % x for x in d)))
open(O + '/table.md', 'w', encoding='utf8').write('\n'.join(lines) + '\n')
print('\n'.join(lines))

# 1. night mask AP per setting, mean bar + one dot per seed
show = [(e, d, g) for e, d, g in ROWS if e in res]
col = {'stage 1': '#8c96c6', 'stage 2': '#2c7fb8', 'voting': '#1b9e77', 'IR distill': '#fdae6b', 'setting B': '#d94801', 'bound': '#bdbdbd'}
fig, ax = plt.subplots(figsize=(9.5, 8.5))
for i, (e, d, g) in enumerate(show):
    m, sd, v = stat(e, 'night_segm')
    ax.barh(i, m, color=col[g], height=.62)
    ax.plot(v, [i] * len(v), 'o', color='k', ms=3.5)
    ax.text(max(v) + .3, i, '%.1f' % m, va='center', fontsize=9)
ax.set_yticks(range(len(show)), [d for _, d, _ in show]); ax.invert_yaxis()
ax.axvline(stat('src_rgb', 'night_segm')[0], color='#636363', ls=':', lw=1)
ax.set_xlabel('night test mask AP (COCO AP@[.5:.95], %), dots = seeds')
ax.set_title('Day (labeled, IR) → night (unlabeled; B: night IR, no labels). Test: night RGB only', fontweight='bold', fontsize=10)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig(O + '/1_night_ap.png', dpi=130); plt.close(fig)

# 2. pseudo-label quality against the hidden night labels (diagnostic only)
pl = [e for e in ('st_rgb', 'st_full', 'st_full_rescue', 'st_single', 'st_ens_rgb', 'st_ens_both', 'st_ens_agree', 'st_irkd', 'st_irlabel', 'st_irunion', 'st_irvote') if e in res]
fig, ax = plt.subplots(1, 3, figsize=(20, 4.4))
for j, (k, t) in enumerate((('pseudo', 'pseudo labels kept'), ('precision50', 'precision (mask IoU ≥ 0.5)'),
                            ('recall50', 'recall of the 1100 night people'))):
    for i, e in enumerate(pl):
        v = [r['pseudo'][k] for r in res[e].values()]
        ax[j].bar(i, np.mean(v), color=plt.get_cmap('tab10')(i), width=.6)
        ax[j].plot([i] * len(v), v, 'o', color='k', ms=3.5)
        ax[j].text(i, np.mean(v), ('%d' if k == 'pseudo' else '%.2f') % np.mean(v), ha='center', va='bottom', fontsize=9)
    TICK = dict(st_rgb='RGB stage 1', st_full_nocheck='full stage 1, no check', st_full='full stage 1 + thermal check', st_full_rescue='thermal rescue',
                st_single='relit teacher, 0.5', st_ens_rgb='vote, RGB', st_ens_ir='vote, IR', st_ens_both='vote, both', st_ens_agree='vote + agree',
                st_irkd='IR-distilled teacher', st_irlabel='B: IR teacher', st_irunion='B: IR + RGB', st_irvote='B: IR vote')
    ax[j].set_xticks(range(len(pl)), [TICK[e].replace(', ', '\n').replace(' + ', '\n+ ') for e in pl])
    ax[j].set_title(t); ax[j].spines[['top', 'right']].set_visible(False)
fig.suptitle('Night pseudo labels scored against the hidden labels (never used for training or selection)', fontweight='bold')
fig.tight_layout(); fig.savefig(O + '/2_pseudo_quality.png', dpi=130); plt.close(fig)

# 3. night test examples, seed 0: ground truth and three models (masks with score > 0.5)
names = read_split(R, 'test')
night = [i for i, n in enumerate(names) if n.endswith('N') and len(objects(R, n, load(R, n)[2])[0]) >= 2]
pick = [night[k] for k in np.linspace(3, len(night) - 3, 4).astype(int)]
models = [(e, t) for e, t in (('src_rgb', 'baseline, day RGB only'), ('st_single_plain', 'relit teacher relabel'), ('st_irlabel', 'B: IR teacher relabel'))
          if os.path.exists('runs_uda/%s_s0/pred_test.json' % e)]
pred = {e: json.load(open('runs_uda/%s_s0/pred_test.json' % e)) for e, _ in models}
cm = plt.get_cmap('tab10')


def paint(rgb, ms):
    o = np.clip(rgb / 255. * 3, 0, 1) * .6
    for k, q in enumerate(ms):
        o[q > 0] = .35 * o[q > 0] + .65 * np.array(cm(k % 10)[:3])
    return o


fig, ax = plt.subplots(len(pick), 1 + len(models), figsize=(3.3 * (1 + len(models)), 2.6 * len(pick)))
for r, i in enumerate(pick):
    rgb, ir, lab = load(R, names[i])
    g = objects(R, names[i], lab)[2]
    panels = [('ground truth: %d people' % len(g), g)]
    for e, t in models:
        ms = [mu.decode(p['segmentation']) for p in pred[e] if p['image_id'] == i and p['score'] > .5]
        panels.append(('%s: %d found' % (t, len(ms)), ms))
    for c, (t, ms) in enumerate(panels):
        ax[r, c].imshow(paint(rgb, ms)); ax[r, c].axis('off')
        ax[r, c].set_title(('%s (RGB 3x brighter)\n' % names[i] if c == 0 else '') + t, fontsize=9)
fig.tight_layout(); fig.savefig(O + '/3_night_examples.png', dpi=90); plt.close(fig)
print('figures in', O)

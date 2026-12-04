"""python analysis/poster_figs.py MFNET_ROOT     poster figures from results/ (CPU, reads saved results only).
Writes figures/poster/: main result, step-by-step gains, who each sensor sees, what did not help, night examples."""
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pycocotools import mask as mu
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from data import load, objects, read_split

R = sys.argv[1] if len(sys.argv) > 1 else 'data/MFNet'
O = 'figures/poster'
os.makedirs(O, exist_ok=True)
INK, INK2, MUTED, GRID = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df'
BLUE, ORANGE, AQUA, GREY = '#2a78d6', '#eb6834', '#1baf7a', '#b9b8b2'
plt.rcParams.update({'font.size': 12, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'text.color': INK, 'axes.titleweight': 'bold', 'axes.titlesize': 13,
                     'figure.facecolor': 'white', 'savefig.facecolor': 'white'})


def res(exp, s, key='night_segm'):
    p = 'results/runs/%s_s%d.json' % (exp, s)
    return json.load(open(p))['test'][key] if os.path.exists(p) else None


def seeds(exp, key='night_segm'):
    return [v for v in (res(exp, s, key) for s in (0, 1, 2)) if v is not None]


MAIN = 'st_irlabel'       # main method: IR teacher labels night IR, score >= 0.5 (common default cut), plain RGB student


def clean(a):
    a.spines[['top', 'right']].set_visible(False)
    a.yaxis.grid(True, color=GRID, lw=.8); a.set_axisbelow(True)


# 1. main result: bars = mean, dots = seeds
rows = [('Day RGB only\n(baseline)', 'src_rgb', GREY), ('Best without\nnight IR', 'st_single_plain', BLUE),
        ('IR teacher labels\nnight (ours)', MAIN, ORANGE)]
fig, a = plt.subplots(figsize=(5.6, 4.9))   # half of the results column, next to p6_visibility (same height)
for i, (name, e, c) in enumerate(rows):
    v = seeds(e)
    a.bar(i, np.mean(v), .66, color=c, zorder=2)
    a.scatter([i] * len(v), v, s=30, color='white', edgecolor=INK, lw=1, zorder=3)
    a.text(i, max(v) + .5, '%.1f' % np.mean(v) + (' ± %.1f' % np.std(v, ddof=1) if len(v) > 1 else ''), ha='center', fontsize=15,
           fontweight='bold' if e == MAIN else 'normal')
a.set_xticks(range(len(rows)), [r[0].replace('IR teacher labels\nnight (ours)', 'Ours: IR teacher\nlabels night') for r in rows], fontsize=13.5)
a.tick_params(axis='y', labelsize=13)
a.set_ylabel('night test mask AP', fontsize=14); a.set_ylim(0, 22); a.set_yticks([0, 5, 10, 15, 20]); clean(a)
g = np.mean(np.array(seeds(MAIN)) - np.array(seeds('src_rgb')))
a.set_title('Mask AP (dots = 3 seeds)', loc='left', fontsize=16, fontweight='bold')
a.text(2, max(seeds(MAIN)) + 2.9, '+%.1f' % g, ha='center', fontsize=17, color=ORANGE, fontweight='bold')
fig.tight_layout(); fig.savefig(O + '/p1_main_result.png', dpi=200); plt.close(fig)

# 2. step by step: each bar changes one thing (same seeds)
steps = [('Day RGB only', 'src_rgb'), ('+ RGB teacher\npseudo labels', 'st_rgb'), ('+ relight teacher\nto night', 'st_single_t7'),
         ('+ threshold\n0.7 → 0.5', 'st_single'), ('Swap teacher:\nIR on night IR', 'st_irlabel')]
m = [np.mean(seeds(e)) for _, e in steps]
fig, a = plt.subplots(figsize=(8.6, 3.7))
for i in range(len(steps)):
    lo = m[i - 1] if i else 0
    c = GREY if i == 0 else ORANGE if steps[i][1] == 'st_irlabel' else BLUE
    a.bar(i, m[i] - lo, .6, bottom=lo, color=c, zorder=2)
    if i:
        a.plot([i - 1 + .3, i - .3], [lo, lo], color=MUTED, lw=1, ls=':')
        a.text(i, m[i] + .3, '%+.1f' % (m[i] - lo), ha='center', fontsize=12, color=INK, fontweight='bold' if i == len(steps) - 1 else 'normal')
    if m[i] - lo > 2:
        a.text(i, (m[i] + lo) / 2, '%.1f' % m[i], ha='center', va='center', fontsize=11, color='white')
    else:
        a.text(i + .33, m[i], '%.1f' % m[i], ha='left', va='center', fontsize=9.5, color=INK2)
a.set_xticks(range(len(steps)), [s[0] for s in steps], fontsize=10)
a.set_ylabel('night test mask AP (mean of 3 seeds)'); a.set_ylim(0, 18.5); clean(a)
a.set_title('What each change adds', loc='left')
fig.tight_layout(); fig.savefig(O + '/p2_step_by_step.png', dpi=200); plt.close(fig)

# 3. who each sensor sees at night (hidden night training labels, diagnosis only)
d = json.load(open('figures/diag_ir.json'))['N']
ra = d['recall_by_area_at_0_5']
lab = ['< 300', '300–800', '800–2000', '> 2000']
x = np.arange(4)
fig, a = plt.subplots(figsize=(7.6, 3.4))
a.bar(x - .19, ra['rgb'], .36, color=BLUE, label='RGB teacher on night RGB', zorder=2)
a.bar(x + .19, ra['ir'], .36, color=ORANGE, label='IR teacher on night IR', zorder=2)
for i in range(4):
    a.text(i - .19, ra['rgb'][i] + .02, '%d%%' % round(100 * ra['rgb'][i]), ha='center', fontsize=10)
    a.text(i + .19, ra['ir'][i] + .02, '%d%%' % round(100 * ra['ir'][i]), ha='center', fontsize=10)
a.set_xticks(x, [l + chr(10) + '(n=%d)' % k for l, k in zip(lab, ra['n'])]); a.set_xlabel('person mask area (pixels)')
a.set_ylabel('share of night people found'); a.set_ylim(0, 1.08); clean(a)
a.legend(frameon=False, loc='upper left', fontsize=10)
a.set_title('At night IR finds %d%% of people, RGB %d%%' % (round(100 * d['recall_at_0_5']['ir']), round(100 * d['recall_at_0_5']['rgb'])), loc='left')
fig.tight_layout(); fig.savefig(O + '/p3_who_is_seen.png', dpi=200); plt.close(fig)

# 4. what did not help: paired difference to its own reference, per seed
tries = [('IR feature distill\n(whole image)', 'src_irkd', 'src_relight'), ('IR feature distill\n(person-weighted)', 'src_irkd_fg', 'src_relight'),
         ('IR feature distill\n(inside boxes)', 'src_irkd_roi', 'src_relight'), ('IR labels + RGB\nlabels (union)', 'st_irunion', 'st_irlabel'),
         ('IR labels + night\npaired distill', 'st_irlabel_kd', 'st_irlabel'), ('3 IR teachers ×\nmirror vote', 'st_irvote', 'st_irlabel')]
fig, a = plt.subplots(figsize=(9, 3.2))
for i, (name, e, ref) in enumerate(tries):
    dd = [res(e, s) - res(ref, s) for s in (0, 1, 2) if res(e, s) is not None and res(ref, s) is not None]
    a.bar(i, np.mean(dd), .55, color=GREY, zorder=2)
    a.scatter([i] * len(dd), dd, s=22, color='white', edgecolor=INK, lw=1, zorder=3)
    a.text(i, min(min(dd), 0) - .12, '%+.2f' % np.mean(dd) + ('' if len(dd) > 1 else '\n(1 seed)'), ha='center', va='top', fontsize=10)
a.axhline(0, color=INK2, lw=1)
a.set_xticks(range(len(tries)), [t[0] for t in tries], fontsize=9.5)
a.set_ylabel('night mask AP change'); a.set_ylim(-1.6, .6); clean(a)
a.axvline(2.5, color=GRID, lw=1)
a.text(1, .42, 'vs. no distillation (no night IR)', ha='center', fontsize=10, color=INK2)
a.text(4, .42, 'vs. IR labels alone', ha='center', fontsize=10, color=INK2)
a.set_title('Things that did not help', loc='left')
fig.tight_layout(); fig.savefig(O + '/p4_did_not_help.png', dpi=200); plt.close(fig)


# 5. night examples: training (RGB | IR | IR-teacher pseudo labels | hidden labels) and test (baseline vs ours)
def overlay(img, masks, color):
    out = img.astype(float).copy()
    c = np.array(matplotlib.colors.to_rgb(color)) * 255
    for mm in masks:
        out[mm] = .45 * out[mm] + .55 * c
        e = mm ^ np.pad(mm, 1)[2:, 1:-1] | mm ^ np.pad(mm, 1)[1:-1, 2:]
        out[e] = c
    return out.clip(0, 255).astype(np.uint8)


def bright(rgb):
    return np.clip(rgb.astype(float) * 3, 0, 255).astype(np.uint8)


pseudo = json.load(open('results/preds/pseudo_%s.json' % MAIN))
pseudo = pseudo.get('labels', pseudo)
train_n = [n for n in read_split(R, 'train') if n.endswith('N') and len(pseudo.get(n, [])) >= 3]
pick = sorted(train_n, key=lambda n: -len(pseudo[n]))[:2]
test_names = read_split(R, 'test')
P = {e: json.load(open('results/preds/%s.pred_test.json' % e)) for e in ('src_rgb_s0', MAIN + '_s0')}
by = {e: {} for e in P}
for e, L in P.items():
    for r in L:
        if r['score'] >= .5:
            by[e].setdefault(r['image_id'], []).append(mu.decode(r['segmentation']).astype(bool))
cand = [i for i, n in enumerate(test_names) if n.endswith('N')]
def hits(ms, G):        # people of the test labels found with mask IoU >= .5
    return sum(any((m & g).sum() / max(1, (m | g).sum()) >= .5 for m in ms) for g in G)


gain = {}
for i in cand:
    G = objects(R, test_names[i], load(R, test_names[i])[2])[2].astype(bool)
    if len(G) >= 3:
        o, b = by[MAIN + '_s0'].get(i, []), by['src_rgb_s0'].get(i, [])
        gain[i] = hits(o, G) - hits(b, G) - .5 * max(0, len(o) - hits(o, G))     # found more, few false masks
cand = sorted(gain, key=lambda i: -gain[i])[:2]

fig, ax = plt.subplots(4, 4, figsize=(15, 10.4))
for r, n in enumerate(pick):
    rgb, ir, lab = load(R, n)
    G = objects(R, n, lab)[2].astype(bool)
    M = [mu.decode(x).astype(bool) for x in pseudo[n]]
    ims = [bright(rgb), np.stack([ir] * 3, -1), overlay(np.stack([ir] * 3, -1), M, ORANGE), overlay(bright(rgb), list(G), AQUA)]
    tt = ['night RGB (3× brighter for display)', 'night IR (training only)', 'IR teacher pseudo labels (%d)' % len(M), 'hidden labels (%d, not used)' % len(G)]
    for c in range(4):
        ax[r, c].imshow(ims[c]); ax[r, c].set_title(tt[c] if r == 0 else '', fontsize=11)
for r, i in enumerate(cand):
    n = test_names[i]
    rgb, ir, lab = load(R, n)
    G = objects(R, n, lab)[2].astype(bool)
    ims = [bright(rgb), overlay(bright(rgb), by['src_rgb_s0'].get(i, []), BLUE), overlay(bright(rgb), by[MAIN + '_s0'].get(i, []), ORANGE),
           overlay(bright(rgb), list(G), AQUA)]
    tt = ['night test RGB (model input)', 'baseline: day RGB only', 'ours: student of the IR teacher', 'test labels']
    for c in range(4):
        ax[r + 2, c].imshow(ims[c]); ax[r + 2, c].set_title(tt[c] if r == 0 else '', fontsize=11)
for a in ax.flat:
    a.set_xticks([]); a.set_yticks([])
    a.spines[:].set_visible(False)
fig.text(.005, .74, 'TRAINING\n(no labels)', fontsize=12, fontweight='bold', rotation=90, va='center')
fig.text(.005, .26, 'TEST\n(RGB only)', fontsize=12, fontweight='bold', rotation=90, va='center')
fig.tight_layout(rect=(.02, 0, 1, 1)); fig.savefig(O + '/p5_night_examples.png', dpi=150); plt.close(fig)
# 5b. compact: the two test rows only (for the poster; the training pseudo labels are in the method diagram)
# poster rows: scenes where the people are visible to a reader in the brightened RGB (picked by eye among the
# top-ranked test images of the rule above), so the difference between the two models is easy to see
POSTER_TEST = ['01357N', '01231N']
fig, ax = plt.subplots(2, 4, figsize=(15, 5.7))
for r, n in enumerate(POSTER_TEST):
    i = test_names.index(n)
    rgb, ir, lab = load(R, n)
    G = objects(R, n, lab)[2].astype(bool)
    mb, mo = by['src_rgb_s0'].get(i, []), by[MAIN + '_s0'].get(i, [])
    ims = [bright(rgb), overlay(bright(rgb), mb, BLUE), overlay(bright(rgb), mo, ORANGE), overlay(bright(rgb), list(G), AQUA)]
    tt = ['night RGB (brightened)', 'baseline: day RGB only', 'ours', 'test labels']
    sub = ['', 'finds %d of %d' % (hits(mb, G), len(G)), 'finds %d of %d' % (hits(mo, G), len(G)), '%d people' % len(G)]
    for c in range(4):
        ax[r, c].imshow(ims[c]); ax[r, c].set_title(tt[c] if r == 0 else '', fontsize=14, fontweight='bold')
        if sub[c]:
            ax[r, c].text(.03, .95, sub[c], transform=ax[r, c].transAxes, fontsize=14, fontweight='bold', va='top', color='white',
                          bbox=dict(facecolor=[BLUE, ORANGE, AQUA][c - 1], edgecolor='none', pad=3))
        ax[r, c].set_xticks([]); ax[r, c].set_yticks([]); ax[r, c].spines[:].set_visible(False)
fig.tight_layout(pad=.4); fig.savefig(O + '/p5b_test_examples.png', dpi=200); plt.close(fig)
print('wrote', sorted(os.listdir(O)))

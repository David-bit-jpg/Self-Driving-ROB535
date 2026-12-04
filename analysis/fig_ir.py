"""python fig_ir.py    figure 5 from figures_uda/diag_ir.json and the IR teacher results (CPU)."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
d = json.load(open('figures_uda/diag_ir.json'))
t = [json.load(open('runs_uda/ir_teacher_s%d/result.json' % s))['test'] for s in (0, 1, 2)]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
lab = ['<300', '300-800', '800-2000', '>2000']
x = np.arange(4)
N = d['N']['recall_by_area_at_0_5']
ax[0].bar(x - .2, N['rgb'], .4, color='#7570b3', label='RGB teacher on night RGB (%.2f overall)' % d['N']['recall_at_0_5']['rgb'])
ax[0].bar(x + .2, N['ir'], .4, color='#d94801', label='IR teacher on night IR (%.2f overall)' % d['N']['recall_at_0_5']['ir'])
ax[0].set_xticks(x, ['%s\nn=%d' % (l, n) for l, n in zip(lab, N['n'])]); ax[0].set_xlabel('person mask area (pixels)'); ax[0].set_ylabel('recall of night people (score >= 0.5)')
ax[0].set_ylim(0, 1.25); ax[0].legend(frameon=False, fontsize=8, loc='upper left')
ax[0].set_title('a) night train images: who can each teacher see?', fontsize=10)
m = lambda k: (np.mean([r[k] for r in t]), np.std([r[k] for r in t], ddof=1))
rgb = [json.load(open('runs_uda/src_rgb_s%d/result.json' % s))['test'] for s in (0, 1, 2)]
mr = lambda k: (np.mean([r[k] for r in rgb]), np.std([r[k] for r in rgb], ddof=1))
for j, (name, f, c) in enumerate((('RGB model on RGB', mr, '#7570b3'), ('IR model on IR', m, '#d94801'))):
    v = [f('day_segm'), f('night_segm')]
    ax[1].bar(np.arange(2) + (j - .5) * .4, [a for a, _ in v], .4, yerr=[b for _, b in v], color=c, label=name, capsize=3)
    for k, (a, _) in enumerate(v):
        ax[1].text(k + (j - .5) * .4, a + 1, '%.1f' % a, ha='center', fontsize=9)
ax[1].set_xticks([0, 1], ['day test', 'night test']); ax[1].set_ylabel('mask AP (3 seeds)')
ax[1].legend(frameon=False, fontsize=8); ax[1].set_title('b) trained on day labels only: IR is light independent', fontsize=10)
for a in ax:
    a.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig('figures_uda/5_ir_vs_rgb.png', dpi=130)

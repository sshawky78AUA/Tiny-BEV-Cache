import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from paired import paired
plt.rcParams.update({'font.size': 7.5, 'font.family': 'serif', 'pdf.fonttype': 42, 'ps.fonttype': 42})
meths = [('oracle', 'Full-info.'), ('coop_lfu', 'Coop. LFU'), ('noncoop', 'Non-coop.'), ('tinybev', 'Logit rule'),
         ('cmarl', 'C-MARL'), ('lru_ft', 'Fixed tier'), ('energy_agnostic', 'Max tier')]
cases = [('dair5', 'base', 'DAIR-V2X-C, default'), ('dair5_scarce', '[75, 400]', 'DAIR-V2X-C, 75 Mb/s'),
         ('nusc5', 'base', 'nuScenes, default'), ('nusc5_scarce', '[75, 400]', 'nuScenes, 75 Mb/s')]
P = {c[2]: paired(f'results5/{c[0]}.jsonl', c[1]) for c in cases}
cols = ['#3b6ea8', '#8fb3dc', '#c0603a', '#e8a98f']
fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.05))
for a, (k, lab, sgn) in zip(ax, (('util', '(a) utility gain (%)', 1), ('backhaul', '(b) backhaul reduction (%)', -1), ('lat_p99', '(c) p99 latency reduction (%)', -1))):
    y = np.arange(len(meths)); h = 0.2
    for i, (c, col) in enumerate(zip(cases, cols)):
        v = [sgn * P[c[2]][m][k][0] for m, _ in meths]; e = [P[c[2]][m][k][1] for m, _ in meths]
        a.barh(y + (i - 1.5) * h, v, h, xerr=e, color=col, label=c[2], error_kw=dict(lw=0.5, capsize=1))
    a.axvline(0, color='k', lw=0.5); a.set_title(lab, fontsize=7.5); a.grid(axis='x', alpha=0.3); a.invert_yaxis()
    a.set_yticks(y); a.set_yticklabels([n for _, n in meths] if a is ax[0] else [])
fig.legend(*ax[0].get_legend_handles_labels(), ncol=4, fontsize=7, loc='upper center', bbox_to_anchor=(0.55, 1.02), frameon=False)
plt.tight_layout(rect=(0, 0, 1, 0.9)); plt.savefig('../paper/V7_CISS_conference/fig_paired_conf.pdf')
plt.savefig('/tmp/claude-0/-home-claude/45f53616-7253-5a94-ba04-43bc668a5521/scratchpad/fpc.png', dpi=130)

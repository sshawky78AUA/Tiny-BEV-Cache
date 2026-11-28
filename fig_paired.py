import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from paired import paired
plt.rcParams.update({'font.size': 9, 'font.family': 'serif'})
meths = [('oracle', 'Full-\ninformation'), ('coop_lfu', 'Coop.\nLFU'), ('noncoop', 'Non-\ncoop.'), ('agnostic', 'Direction-\nagnostic'),
         ('tinybev', 'Logit\nrule'), ('cmarl', 'C-MARL'), ('lru_ft', 'Fixed\ntier'), ('energy_agnostic', 'Max\ntier')]
cases = [('dair5', 'base', 'DAIR-V2X-C, default'), ('dair5_scarce', '[75, 400]', 'DAIR-V2X-C, 75 Mb/s'),
         ('nusc5', 'base', 'nuScenes, default'), ('nusc5_scarce', '[75, 400]', 'nuScenes, 75 Mb/s')]
P = {c[2]: paired(f'results5/{c[0]}.jsonl', c[1]) for c in cases}
cols = ['#3b6ea8', '#8fb3dc', '#c0603a', '#e8a98f']
fig, ax = plt.subplots(3, 1, figsize=(7.2, 6.4), sharex=True)
for a, (k, lab, sgn) in zip(ax, (('util', 'utility gain (%)', 1), ('backhaul', 'backhaul reduction (%)', -1), ('lat_p99', 'p99 latency reduction (%)', -1))):
    x = np.arange(len(meths)); w = 0.2
    for i, (c, col) in enumerate(zip(cases, cols)):
        v = [sgn * P[c[2]][m][k][0] for m, _ in meths]; e = [P[c[2]][m][k][1] for m, _ in meths]
        a.bar(x + (i - 1.5) * w, v, w, yerr=e, color=col, label=c[2], error_kw=dict(lw=0.7, capsize=1.5))
    a.axhline(0, color='k', lw=0.6); a.set_ylabel(lab); a.grid(axis='y', alpha=0.3)
ax[0].legend(ncol=4, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, 1.28), frameon=False)
ax[-1].set_xticks(np.arange(len(meths))); ax[-1].set_xticklabels([n for _, n in meths], fontsize=8)
plt.tight_layout(); plt.savefig('fig_paired.pdf')
plt.savefig('fig_paired.png', dpi=150)

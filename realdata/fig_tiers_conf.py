import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 7.5, 'font.family': 'serif', 'pdf.fonttype': 42, 'ps.fonttype': 42})
E = json.load(open('cross_eval.json')); T = json.load(open('tiers_intent_sim.json')); MO = json.load(open('motion_only.json'))
lat = [0.1] + [d * 1e3 for d in T['d_h7']]
fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.9), sharey=True)
for a, ds, name in ((ax[0], 'dair', '(a) DAIR-V2X-C'), (ax[1], 'nusc', '(b) nuScenes')):
    keys = [f'{ds} ctrv sign1'] + [f'{ds} in-domain CV w{w}' for w in (4, 8, 16, 32)]
    for met, mk, lab, c in (('top1', 'o-', 'top-1, all frames', '#3b6ea8'), ('turn', 's--', 'top-1, turning frames', '#c0603a')):
        a.plot(lat, [100 * E[k][met] for k in keys], mk, ms=3, lw=1, color=c, label=lab)
        a.axhline(100 * MO[ds][met], color=c, lw=0.7, ls=':')
    a.axhline(100 * E[f'{ds} majority']['top1'], color='gray', lw=0.7)
    a.set_xscale('log'); a.set_xticks(lat); a.set_xticklabels(['phys.', '10', '30', '99', '312'], fontsize=6.5)
    a.set_title(name, fontsize=7.5); a.set_ylim(0, 85); a.grid(alpha=0.3); a.set_xlabel('latency (ms)', fontsize=7)
ax[0].set_ylabel('accuracy (%)')
h, l = ax[0].get_legend_handles_labels()
from matplotlib.lines import Line2D
h += [Line2D([], [], color='gray', lw=0.7), Line2D([], [], color='k', lw=0.7, ls=':')]; l += ['always straight', 'motion trees']
fig.legend(h, l, ncol=2, fontsize=6.3, loc='upper center', bbox_to_anchor=(0.53, 1.01), frameon=False)
plt.tight_layout(rect=(0, 0, 1, 0.84), w_pad=0.4); plt.savefig('../paper/V7_CISS_conference/fig_tiers_conf.pdf')
plt.savefig('/tmp/claude-0/-home-claude/45f53616-7253-5a94-ba04-43bc668a5521/scratchpad/ftc.png', dpi=200)

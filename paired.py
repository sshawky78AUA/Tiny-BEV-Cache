"""Paired-by-seed differences of Tiny-BEV-Cache-H against each method (same traffic, catalogs, demand per seed)."""
import json, collections, numpy as np, sys
from scipy import stats
def paired(f, case, keys=('util', 'success', 'backhaul', 'lat_p99', 'energy_ratio')):
    R = collections.defaultdict(dict)
    for l in open(f):
        s, m, c, seed, r = json.loads(l)
        if str(c) == case: R[m][seed] = r
    ref = R['tinybev_h']; out = {}
    for m in R:
        if m == 'tinybev_h': continue
        sd = sorted(set(ref) & set(R[m])); row = {}
        for k in keys:
            a = np.array([ref[s][k] for s in sd]); b = np.array([R[m][s][k] for s in sd])
            d = (a - b) / b * 100; h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            row[k] = (d.mean(), h)
        out[m] = row
    return out
if __name__ == '__main__':
    f, case = sys.argv[1], sys.argv[2]
    for m, row in paired(f, case).items():
        print(f'{m:16s}', '  '.join(f'{k} {v[0]:+.1f}±{v[1]:.1f}%' for k, v in row.items()))

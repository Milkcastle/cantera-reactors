"""Phase 5 그림 + G6 점검 (phase5_main_* CSV 에서)."""
import sys, csv, json; sys.path.insert(0, '.')
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from src import io_utils as io
def rd(n):
    L = open(io.TABLES / n, encoding='utf-8-sig').read().splitlines()[1:]
    return list(csv.DictReader(L))
ext = rd('phase5_main_tau_ext_basin.csv'); br = rd('phase5_main_lit_branch.csv'); rv = rd('phase5_main_ic_revalidation.csv')
f = lambda x: float(x) if x not in ('', 'nan', None) else np.nan
# G6
el = [f(r[k]) for r in rv for k in r if k.endswith('elem_ratio')] + [f(r['elem_ratio']) for r in br]
sy = [f(r[k]) for r in rv for k in r if k.endswith('sumY_dev')] + [f(r['sumY_dev']) for r in br]
st = [r[k] for r in rv for k in r if k.endswith('_status')] + [r['status'] for r in br]
known = {'lit', 'extinguished', 'cold_steady', 'no_lit_branch'}
print('G6 elem max %.2e  sumY max %.2e  unclassified %d  statuses %s' % (np.nanmax(el), np.nanmax(sy), sum(s not in known for s in st), sorted(set(st))))
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
cm = plt.get_cmap('viridis')
phis = [f(e['phi']) for e in ext]
for i, e in enumerate(ext):
    p = f(e['phi'])
    b = sorted([(f(r['tau_s']), f(r['T_ss_K'])) for r in br if f(r['phi']) == p and r['status'] == 'lit'])
    if b:
        ax[0].semilogx(*zip(*b), '.-', c=cm(i / 9), label=f'φ {p:g}', ms=3)
        ax[0].axvline(f(e['tau_ext_s']), c=cm(i / 9), lw=0.4, ls=':')
ax[0].set_xlabel('τ [s]'); ax[0].set_ylabel('T_ss [K] (lit branch, continuation)'); ax[0].legend(fontsize=6, ncol=2)
ax[1].semilogy(phis, [f(e['tau_ext_s']) for e in ext], 'o-', label='tau_ext (continuation)')
ax[1].semilogy(phis, [f(e['tau_basin_s']) for e in ext], 's--', label='tau_basin (equilibrium IC)')
for t in (1e-3, 1e-2, 1e-1): ax[1].axhline(t, c='gray', lw=0.5)
ax[1].set_xlabel('φ'); ax[1].set_ylabel('τ [s]'); ax[1].legend(fontsize=7)
for r in rv:
    p, t = f(r['phi']), f(r['tau_s'])
    if r['cont_status'] == 'no_lit_branch': c, m = 'k', 'x'
    elif r['ic_dependent'] == 'True': c, m = 'r', 'D'
    else: c, m = 'g', 'o'
    ax[2].semilogy(p, t, m, c=c, ms=8)
ax[2].semilogy([], [], 'go', label='IC-independent (eq & cont lit)'); ax[2].semilogy([], [], 'rD', label='IC-dependent')
ax[2].semilogy([], [], 'kx', label='no lit branch (tau < tau_ext)')
ax[2].fill_between(phis, [f(e['tau_ext_s']) for e in ext], [f(e['tau_basin_s']) for e in ext], color='r', alpha=0.15, label='tau_ext < tau < tau_basin')
ax[2].set_xlabel('φ'); ax[2].set_ylabel('τ [s]'); ax[2].legend(fontsize=6); ax[2].set_ylim(3e-5, 0.3)
fig.tight_layout(); fig.savefig(io.FIGURES / 'phase5_ic_map.png', dpi=150)
print('fig saved')

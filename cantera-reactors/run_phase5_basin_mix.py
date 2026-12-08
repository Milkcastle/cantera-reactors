"""P5-D1: φ 0.6, τ 1 ms 흡인영역 경계 α* — IC = α·(lit 해) + (1−α)·(HP 평형), T 와 Y 모두 선형 혼합."""
import sys, warnings; sys.path.insert(0, '.'); warnings.filterwarnings('ignore')
import cantera as ct, numpy as np
from src import cstr as C, settings
from src.mech import make_gas
P = ct.one_atm; phi = 0.6; tau = 1e-3; E, H = settings.ADOPTED_EPS, settings.ADOPTED_H
init = None
for t in (1e-2, 5e-3, 2e-3, 1e-3):
    s = C.solve_cstr(300.0, P, phi, t, init_TPY=init, eps=E, H=H); init = (s.T_ss, s.P_ss, s.Y)
lit = s; g = make_gas(300.0, P, phi); g.equilibrate('HP'); Te, Ye = g.T, np.array(g.Y)
print(f'lit: {lit.status} T {lit.T_ss:.2f} K ; eq: T {Te:.2f} K', flush=True)
n = g.species_names
for k in ('CH4', 'CO', 'H2', 'OH', 'H', 'O', 'CH2O'):
    print(f'  Y_{k}: lit {lit.Y[n.index(k)]:.3e}  eq {Ye[n.index(k)]:.3e}')
def run(a):
    T = a * lit.T_ss + (1 - a) * Te; Y = a * lit.Y + (1 - a) * Ye
    return C.solve_cstr(300.0, P, phi, tau, init_TPY=(T, P, Y / Y.sum()), eps=E, H=H).status
lo, hi = 0.0, 1.0
print('a=0', run(0.0), ' a=1', run(1.0), flush=True)
while hi - lo > 2e-3:
    m = 0.5 * (lo + hi); st = run(m); print(f'  a {m:.4f} {st}', flush=True)
    if st == C.STATUS_LIT: hi = m
    else: lo = m
print(f'alpha* = {0.5*(lo+hi):.4f}  [{lo:.4f}, {hi:.4f}]')

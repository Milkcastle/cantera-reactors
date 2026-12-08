"""φ 0.6 τ_basin (평형 IC 흡인영역 한계) 이분 — Phase 2 τ_basin/τ_ext = 2.661 (φ 1.0) 예측 검증용 diagnostic."""
import sys, warnings; sys.path.insert(0, '.'); warnings.filterwarnings('ignore')
import cantera as ct, numpy as np
from src import cstr as C, settings
P = ct.one_atm; phi = 0.6; TEXT = 3.8565e-4
def st(tau):
    return C.solve_cstr(300.0, P, phi, tau, init_TPY=None, eps=settings.ADOPTED_EPS, H=settings.ADOPTED_H).status
lo, hi = 1.0e-3, 4.0e-3
print('lo', lo, st(lo), ' hi', hi, st(hi), flush=True)
while (hi - lo) / hi > 0.002:
    mid = float(np.sqrt(lo * hi)); s = st(mid)
    print(f'  tau {mid:.5e} {s}', flush=True)
    if s == C.STATUS_LIT: hi = mid
    else: lo = mid
tb = float(np.sqrt(lo * hi))
print(f'tau_basin(0.6) = {tb:.4e} s  [{lo:.4e}, {hi:.4e}]  tau_basin/tau_ext = {tb/TEXT:.3f}')

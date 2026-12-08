"""Phase 5 드라이버 (지시서 v19) — 초기조건 의존성과 분기 구조.

    python run_phase5.py pilot   # φ 0.5, 0.6, 0.7, 1.4
    python run_phase5.py main    # φ 0.5 … 1.4 전부
"""

from __future__ import annotations

import json
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cantera as ct
import numpy as np

from src import cstr as C
from src import io_utils as io
from src import nox
from src import settings
from src.mech import make_gas

warnings.filterwarnings("ignore")
P = ct.one_atm
T_IN = 300.0
EPS, H = settings.ADOPTED_EPS, settings.ADOPTED_H
PHIS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]
TAUS = [1e-3, 1e-2, 1e-1]
CHAIN = [1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.002, 0.0015, 0.001]   # 연속 추적 사슬 (τ ↓)
FU4 = {0.5: 1.6220e-03, 0.6: 3.8565e-04, 0.7: 1.7722e-04, 1.0: 7.8927e-05}
BASIN06 = 1.1661e-03


def meta(**kw):
    m = io.provenance(T_in=f"{T_IN} K", P=f"{P} Pa", rtol=settings.ADOPTED_RTOL,
                      atol=settings.ADOPTED_ATOL, eps=EPS, H=H, brief="v19 (28aca3d)")
    m.update(kw)
    return m


def fmt(rows):
    return [{k: (f"{v:.6e}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows]


def summ(s, gas, Yin):
    n = s.species_names
    out = {"status": s.status, "T_ss_K": s.T_ss, "X_NO": float(s.X[n.index("NO")]),
           "R_final": s.R_final, "R_nox": s.R_nox, "nox_converged": s.nox_converged,
           "elem_ratio": s.elem_err_max, "sumY_dev": s.sumY_dev_max,
           "t_to_steady_over_tau": s.t_to_steady_over_tau}
    if s.status == C.STATUS_LIT:
        out["NO_ppm_15O2dry"] = nox.ppm_15o2_dry(s.X, n, "NO")
        out["eta_star_H2"] = nox.efficiency(gas, s.Y, Yin, T_out=s.T_ss, P=P)["eta_star_H2"]
    return out


def run_phi(phi):
    warnings.filterwarnings("ignore")
    gas = ct.Solution("gri30.yaml")
    gin = make_gas(T_IN, P, phi); Yin = np.array(gin.Y)
    # (A) τ_ext — find_tau_ext (하강 스윕 + 이분)
    ex = C.find_tau_ext(T_IN, P, phi, EPS, H=H, tol_rel=0.005)
    branch = [{"phi": phi, "tau_s": s.tau, "source": "find_tau_ext", **summ(s, gas, Yin)}
              for s in ex.states]
    # (A') 연속 추적 사슬: 평형 IC 로 τ = 1 s 에서 시작, 직전 lit 해를 IC 로
    cont = {}
    init = None
    for tau in CHAIN:
        if tau < ex.tau_lit * 0.999:
            break
        s = C.solve_cstr(T_IN, P, phi, tau, init_TPY=init, eps=EPS, H=H, branch="cont")
        branch.append({"phi": phi, "tau_s": tau, "source": "chain", **summ(s, gas, Yin)})
        if s.status != C.STATUS_LIT:
            break
        init = (s.T_ss, s.P_ss, s.Y)
        cont[tau] = s
    # (B) τ_basin — 평형 IC 이분 (log τ), 상대 브래킷 ≤ 2e-3
    def eq_status(tau):
        return C.solve_cstr(T_IN, P, phi, tau, init_TPY=None, eps=EPS, H=H).status
    lo, hi = ex.tau_lit, ex.tau_lit * 2
    basin_note = ""
    if eq_status(lo) == C.STATUS_LIT:
        basin_note = "평형 IC 가 τ_lit(브래킷 상단) 에서도 lit → τ_basin ≤ τ_lit"
        tb, blo, bhi = lo, float("nan"), lo
    else:
        k = 0
        while eq_status(hi) != C.STATUS_LIT and k < 8:
            lo, hi = hi, hi * 2; k += 1
        while (hi - lo) / hi > 2e-3:
            mid = float(np.sqrt(lo * hi))
            if eq_status(mid) == C.STATUS_LIT: hi = mid
            else: lo = mid
        tb, blo, bhi = float(np.sqrt(lo * hi)), lo, hi
    ext = {"phi": phi, "tau_ext_s": ex.tau_ext, "tau_lit_s": ex.tau_lit, "tau_non_s": ex.tau_non,
           "ext_rel_width": ex.rel_width, "n_indet_ext": ex.n_indeterminate,
           "tau_basin_s": tb, "basin_lo_s": blo, "basin_hi_s": bhi,
           "basin_over_ext": tb / ex.tau_ext, "basin_note": basin_note}
    # (C) Phase 4 30 점 재검증: 평형 IC / 연속 추적 IC / 유입 IC
    reval = []
    for tau in TAUS:
        r = {"phi": phi, "tau_s": tau}
        se = C.solve_cstr(T_IN, P, phi, tau, init_TPY=None, eps=EPS, H=H)
        si = C.solve_cstr(T_IN, P, phi, tau, init_TPY=(T_IN, P, Yin), eps=EPS, H=H)
        sc = cont.get(tau)
        for tag, s in (("eq", se), ("inlet", si), ("cont", sc)):
            if s is None:
                r[f"{tag}_status"] = "no_lit_branch" if tag == "cont" else "nan"
                continue
            d = summ(s, gas, Yin)
            for k in ("status", "T_ss_K", "X_NO", "R_nox", "NO_ppm_15O2dry", "eta_star_H2",
                      "elem_ratio", "sumY_dev"):
                if k in d:
                    r[f"{tag}_{k}"] = d[k]
        # v19 §3: IC 의존 = 평형 IC 와 연속 추적 IC 의 lit 여부가 다름. lit 분기가 없으면 의존 아님.
        r["ic_dependent"] = (sc is not None) and (r["eq_status"] != C.STATUS_LIT)
        if sc is not None and r["eq_status"] == C.STATUS_LIT:
            r["dT_eq_cont_K"] = r["eq_T_ss_K"] - r["cont_T_ss_K"]
            r["dNO_rel_eq_cont"] = (r["eq_X_NO"] - r["cont_X_NO"]) / r["cont_X_NO"]
        r["bistable"] = (sc is not None) and (r["inlet_status"] != C.STATUS_LIT)
        reval.append(r)
    return ext, branch, reval


def run(phis, tag):
    with Pool(min(12, len(phis))) as pool:
        out = pool.map(run_phi, phis)
    ext = [o[0] for o in out]; branch = [x for o in out for x in o[1]]
    reval = [x for o in out for x in o[2]]
    keys = sorted({k for r in reval for k in r}, key=lambda k: (k not in ("phi", "tau_s"), k))
    io.write_table(io.TABLES / f"phase5_{tag}_tau_ext_basin.csv", fmt(ext), meta(purpose=f"Phase 5 {tag}: τ_ext, τ_basin"))
    io.write_table(io.TABLES / f"phase5_{tag}_lit_branch.csv", fmt(branch),
                   meta(purpose=f"Phase 5 {tag}: 연속 추적 분기 상태"),
                   fieldnames=sorted({k for r in branch for k in r}, key=lambda k: (k not in ("phi", "tau_s", "source"), k)))
    io.write_table(io.TABLES / f"phase5_{tag}_ic_revalidation.csv", fmt(reval),
                   meta(purpose=f"Phase 5 {tag}: 세 IC 재검증 (Full)"), fieldnames=keys)
    print("=== τ_ext / τ_basin ===")
    for e in ext:
        ref = FU4.get(e["phi"])
        d = f" Δrel {abs(e['tau_ext_s'] / ref - 1):.2e}" if ref else ""
        print(f"φ {e['phi']:.1f} τ_ext {e['tau_ext_s']:.4e}{d}  τ_basin {e['tau_basin_s']:.4e}"
              f"  ratio {e['basin_over_ext']:.3f} {e['basin_note']}", flush=True)
    print("=== 재검증 ===")
    for r in reval:
        print(f"φ {r['phi']:.1f} τ {r['tau_s']:.0e}  eq {r['eq_status']:13s} inlet {r['inlet_status']:13s} "
              f"cont {r.get('cont_status','-'):13s} IC의존 {r['ic_dependent']}  "
              f"dT {r.get('dT_eq_cont_K', float('nan')):+.3e}  dNO {r.get('dNO_rel_eq_cont', float('nan')):+.2e}", flush=True)
    json.dump({"ext": ext, "reval": reval}, open(io.TABLES / f"phase5_{tag}_summary.json", "w"),
              indent=1, default=str)
    return ext, branch, reval


if __name__ == "__main__":
    if sys.argv[1] == "pilot":
        run([0.5, 0.6, 0.7, 1.4], "pilot")
    else:
        run(PHIS, "main")

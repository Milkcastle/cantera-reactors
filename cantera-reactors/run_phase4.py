"""Phase 4 드라이버 (지시서 v18) — NOx 대 연소 효율.

    python run_phase4.py pilot     # v18 §5 파일럿
    python run_phase4.py main      # 본계산 (파일럿이 깨끗할 때만, v18 진행 규칙)

정의 (v18 §2.3, §9 — 사전 등록, 커밋 d0befc2):
  η_CO = 1 − (Y_CH4 LHV_CH4 + Y_CO LHV_CO)/(Y_CH4,in LHV_CH4)
  η_H2 = 위 + Y_H2 LHV_H2 항
  NO_corr [ppm @15 % O2, dry] = X_NO,dry·1e6·(20.9−15)/(20.9−100·X_O2,dry)
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cantera as ct
import numpy as np

from src import cstr as C
from src import io_utils as io
from src import nox
from src import pfr
from src import settings
from src.mech import make_gas

warnings.filterwarnings("ignore")

P = ct.one_atm
T_IN = 300.0
G = 1.0
PHIS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]
TAUS = [1e-3, 1e-2, 1e-1]
TAU1_B = 1e-3                    # (B) 1차 영역 CSTR
TAU2_B = [1e-3, 1e-2, 1e-1]      # (B) PFR 체류시간


def hr(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78, flush=True)


def meta(**kw):
    m = io.provenance(T_in=f"{T_IN} K", P=f"{P} Pa", rtol=settings.ADOPTED_RTOL,
                      atol=settings.ADOPTED_ATOL, eps=settings.ADOPTED_EPS,
                      H=settings.ADOPTED_H, brief="v18 (d0befc2)")
    m.update(kw)
    return m


# --------------------------------------------------------------------------
# 한 점 — CSTR (주 계산)
# --------------------------------------------------------------------------
def cstr_point(job):
    warnings.filterwarnings("ignore")
    phi, tau, mode = job
    gas = ct.Solution("gri30.yaml")
    mult = nox.multipliers(gas, mode)
    s = C.solve_cstr(T_IN, P, phi, tau, init_TPY=None, eps=settings.ADOPTED_EPS,
                     H=settings.ADOPTED_H, multipliers=mult or None)
    gin = make_gas(T_IN, P, phi)
    status_hot_ic = s.status
    value_source = "평형 IC 정상상태"
    if s.status == C.STATUS_EXT:
        # 붕괴 조기 종료 상태는 정상상태가 아니다 (파일럿 발견 1). 같은 (φ, τ) 를
        # 유입 IC 로 다시 풀어 냉분기 정상상태를 곡선 값으로 쓴다. 라벨은 유지.
        s = C.solve_cstr(T_IN, P, phi, tau, init_TPY=(T_IN, P, np.array(gin.Y)),
                         eps=settings.ADOPTED_EPS, H=settings.ADOPTED_H,
                         multipliers=mult or None)
        value_source = f"유입 IC 재계산 ({s.status})"
    e = nox.efficiency(gas, s.Y, np.array(gin.Y))
    names = s.species_names
    out = {"phi": phi, "tau_s": tau, "mode": mode, "status": status_hot_ic,
           "value_source": value_source,
           "T_ss_K": s.T_ss, "R_final": s.R_final, "R_nox": s.R_nox,
           "nox_converged": s.nox_converged,
           "X_NO": float(s.X[names.index("NO")]), "X_NO2": float(s.X[names.index("NO2")]),
           "X_N2O": float(s.X[names.index("N2O")]),
           "X_CO": float(s.X[names.index("CO")]), "X_O2": float(s.X[names.index("O2")]),
           "X_H2": float(s.X[names.index("H2")]), "X_CH4": float(s.X[names.index("CH4")]),
           "NO_ppm_15O2dry": nox.ppm_15o2_dry(s.X, names, "NO"),
           "NOx_ppm_15O2dry": nox.ppm_15o2_dry(s.X, names, "NO")
           + nox.ppm_15o2_dry(s.X, names, "NO2"),
           "X_NO_over_eq": s.X_NO_over_eq,
           "eta_CO": e["eta_CO"], "eta_H2": e["eta_H2"],
           "loss_CH4": e["loss_CH4"], "loss_CO": e["loss_CO"], "loss_H2": e["loss_H2"],
           "elem_ratio": s.elem_err_max, "sumY_dev": s.sumY_dev_max,
           "n_steps": s.n_steps, "wall_s": s.wall_time_s, "message": s.message.strip()}
    return out, (s.T_ss, s.Y)


# --------------------------------------------------------------------------
# (B) CSTR(τ1) → PFR
# --------------------------------------------------------------------------
def train_point(job):
    warnings.filterwarnings("ignore")
    phi, mode = job
    gas = ct.Solution("gri30.yaml")
    mult = nox.multipliers(gas, mode)
    s = C.solve_cstr(T_IN, P, phi, TAU1_B, init_TPY=None, eps=settings.ADOPTED_EPS,
                     H=settings.ADOPTED_H, multipliers=mult or None)
    rows = []
    if s.status != C.STATUS_LIT:
        rows.append({"phi": phi, "mode": mode, "tau2_s": float("nan"),
                     "cstr_status": s.status, "note": "1차 CSTR 점화 분기 없음 → PFR 생략"})
        return rows
    t0 = time.perf_counter()
    zr = pfr.integrate_pfr_z(s.T_ss, P, s.Y, G, 5.0, rtol=settings.ADOPTED_RTOL,
                             atol_T=1e-4, atol_Y=1e-18, t_target=max(TAU2_B) * 1.0001,
                             dense=True, multipliers=mult or None)
    wall = time.perf_counter() - t0
    names = zr.species_names
    gin = make_gas(T_IN, P, phi)
    from scipy.optimize import brentq
    for t2 in TAU2_B:
        k = int(np.searchsorted(zr.t, t2))
        zs = brentq(lambda z: float(zr.sol.sol(z)[-1]) - t2, zr.z[k - 1], zr.z[k])
        y = zr.sol.sol(zs); T, Y = float(y[0]), y[1:-1]
        gas.TPY = T, P, Y; X = np.array(gas.X)
        e = nox.efficiency(gas, Y, np.array(gin.Y))
        rows.append({"phi": phi, "mode": mode, "tau2_s": t2, "cstr_status": s.status,
                     "T_K": T, "X_NO": float(X[names.index("NO")]),
                     "X_CO": float(X[names.index("CO")]),
                     "NO_ppm_15O2dry": nox.ppm_15o2_dry(X, names, "NO"),
                     "eta_CO": e["eta_CO"], "eta_H2": e["eta_H2"],
                     "sumY_dev": float(abs(Y.sum() - 1)), "pfr_wall_s": wall,
                     "pfr_status": zr.status, "note": ""})
    return rows


# --------------------------------------------------------------------------
# P4-G1/G2 측정법 (v18 결정 5)
# --------------------------------------------------------------------------
DTS = [-150.0, -100.0, -50.0, 0.0, 50.0, 100.0, 150.0]


def eor(phi, re_equil=False):
    gas = make_gas(T_IN, P, phi); gas.equilibrate("HP")
    Tad = float(gas.T)
    rows = []
    for dT in DTS:
        T = Tad + dT
        if re_equil:
            g = make_gas(T_IN, P, phi); g.TP = T, P; g.equilibrate("TP")
            Y = nox.nitrogen_free_state(g)
        else:
            Y = nox.nitrogen_free_state(gas)
        w = nox.omega_no(ct.Solution("gri30.yaml"), T, P, Y)
        rows.append((T, w))
    T = np.array([r[0] for r in rows]); w = np.array([r[1] for r in rows])
    a = np.polyfit(1.0 / T, np.log(w), 1)
    resid = np.log(w) - np.polyval(a, 1.0 / T)
    w0 = w[DTS.index(0.0)]; w100 = w[DTS.index(100.0)]
    return {"phi": phi, "T_ad_K": Tad, "E_over_R_K": float(-a[0]),
            "max_abs_resid_ln": float(np.max(np.abs(resid))),
            "ratio_plus100K": float(w100 / w0), "re_equil": re_equil,
            "T": T.tolist(), "omega": w.tolist()}


# ==========================================================================
# 파일럿 (v18 §5)
# ==========================================================================
def run_pilot():
    out = {}
    hr("파일럿 1 — 차단 집합 (P4-G5 예비)")
    gas = ct.Solution("gri30.yaml")
    d = nox.describe_sets(gas)
    eqs = gas.reaction_equations()
    print(f"  전체 반응 {d['n_reactions']}, N 화학 {len(d['n_chemistry'])}, "
          f"Zeldovich {len(d['zeldovich'])}, prompt 개시 {len(d['prompt'])}, "
          f"Thermal 차단 {len(d['thermal_blocked'])}; [141] = {d['idx_141']}")
    print("  Zeldovich:"); [print(f"    [{j}] {eqs[j]}") for j in d["zeldovich"]]
    print("  prompt 개시 (NoPrompt 차단):"); [print(f"    [{j}] {eqs[j]}") for j in d["prompt"]]
    print(f"  [141] {eqs[d['idx_141'][0]]} — N 화학 아님, 어느 차단 집합에도 없음 (assert 통과)")
    rows = []
    for j in sorted(set(d["n_chemistry"]) | set(d["idx_141"])):
        rows.append({"index": j, "equation": eqs[j], "n_chemistry": j in d["n_chemistry"],
                     "zeldovich": j in d["zeldovich"], "prompt_init": j in d["prompt"],
                     "blocked_Thermal": j in d["thermal_blocked"],
                     "blocked_NoPrompt": j in d["prompt"]})
    io.write_table(io.TABLES / "phase4_reaction_sets.csv", rows,
                   meta(purpose="P4-G5 경로 집합 (자료 모델 정의, 사람 확인용)",
                        n_reactions=d["n_reactions"]))
    out["sets"] = {"n_reactions": d["n_reactions"], "n_chem": len(d["n_chemistry"]),
                   "zeldovich": d["zeldovich"], "prompt": d["prompt"],
                   "n_thermal_blocked": len(d["thermal_blocked"]), "idx_141": d["idx_141"]}

    hr("파일럿 2·3 — 꼭짓점 φ{0.5,1.0,1.4} × τ{1,100} ms × 3 모드 (CSTR, T_in=300 K)")
    jobs = [(phi, tau, m) for phi in (0.5, 1.0, 1.4) for tau in (1e-3, 1e-1)
            for m in nox.MODES]
    t0 = time.perf_counter()
    with Pool(9) as pool:
        res = pool.map(cstr_point, jobs)
    wall_all = time.perf_counter() - t0
    prow = [r for r, _ in res]
    for r in prow:
        print(f"  φ={r['phi']} τ={r['tau_s']*1e3:g} ms {r['mode']:<8s}: {r['status']:<12s} "
              f"T={r['T_ss_K']:.2f} K X_NO={r['X_NO']:.3e} NO*={r['NO_ppm_15O2dry']:.3g} ppm "
              f"η_H2={r['eta_H2']:.5f} R={r['R_final']:.1e} NOx수렴={r['nox_converged']} "
              f"{r['wall_s']:.1f} s")
    io.write_table(io.TABLES / "phase4_pilot_vertices.csv",
                   [{k: (f"{v:.6e}" if isinstance(v, float) else v) for k, v in r.items()}
                    for r in prow], meta(purpose="Phase 4 파일럿 꼭짓점"))
    # P4-D1 예비: 차단에 따른 T 변화
    print("  P4-D1 예비 — 차단에 따른 T_ss 변화 [K]:")
    for phi in (0.5, 1.0, 1.4):
        for tau in (1e-3, 1e-1):
            g = {r["mode"]: r for r in prow if r["phi"] == phi and r["tau_s"] == tau}
            print(f"    φ={phi} τ={tau*1e3:g} ms: Thermal {g['Thermal']['T_ss_K']-g['Full']['T_ss_K']:+.3f}, "
                  f"NoPrompt {g['NoPrompt']['T_ss_K']-g['Full']['T_ss_K']:+.3f}")
    out["vertices"] = prow
    out["vertices_wall_parallel_s"] = wall_all

    hr("파일럿 4 — P4-G1 측정법 시험 (φ = 0.6)")
    a = eor(0.6); b = eor(0.6, re_equil=True)
    print(f"  조성 고정: T_ad={a['T_ad_K']:.2f} K, E/R = {a['E_over_R_K']:.0f} K "
          f"(회귀 잔차 max {a['max_abs_resid_ln']:.2e}), +100 K 비 {a['ratio_plus100K']:.3f}")
    print(f"  (diagnostic) O 재평형: E/R = {b['E_over_R_K']:.0f} K, +100 K 비 {b['ratio_plus100K']:.3f}")
    out["eor_pilot"] = {"fixed": a, "re_equil": b}

    hr("파일럿 5 — (B) CSTR(1 ms) → PFR 1회 (φ=1.0, Full) 소요시간")
    t0 = time.perf_counter()
    tr = train_point((1.0, "Full"))
    wtr = time.perf_counter() - t0
    for r in tr:
        print(f"  τ2={r['tau2_s']*1e3:g} ms: T={r['T_K']:.2f} K X_NO={r['X_NO']:.3e} "
              f"X_CO={r['X_CO']:.3e} η_H2={r['eta_H2']:.5f}")
    print(f"  벽시계 {wtr:.1f} s (PFR {tr[0]['pfr_wall_s']:.1f} s)")
    out["train_pilot"] = tr

    hr("소요시간 추정")
    ws = [r["wall_s"] for r in prow]
    per_cstr = float(np.mean(ws)); max_cstr = float(np.max(ws))
    n_cstr = len(PHIS) * len(TAUS) * len(nox.MODES)
    n_train = len(PHIS) * len(nox.MODES)
    serial = n_cstr * per_cstr + n_train * wtr
    par = serial / 12
    print(f"  CSTR {n_cstr} 점 × 평균 {per_cstr:.1f} s (최대 {max_cstr:.1f}) + 직렬 {n_train} 점 × "
          f"{wtr:.1f} s = 직렬 {serial/60:.1f} 분, 12 병렬 ≈ {par/60:.1f} 분")
    out["estimate"] = {"serial_s": serial, "parallel12_s": par, "per_cstr_s": per_cstr,
                       "per_train_s": wtr}
    (io.TABLES / "phase4_pilot_summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


if __name__ == "__main__":
    {"pilot": run_pilot}[sys.argv[1]]()

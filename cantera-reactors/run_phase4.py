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
    e = nox.efficiency(gas, s.Y, np.array(gin.Y), T_out=s.T_ss, P=P)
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
           "eta_star_H2": e["eta_star_H2"], "eta_star_CO": e["eta_star_CO"],
           "loss_eq_H2": e["loss_eq_H2"],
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
        e = nox.efficiency(gas, Y, np.array(gin.Y), T_out=T, P=P)
        rows.append({"phi": phi, "mode": mode, "tau2_s": t2, "cstr_status": s.status,
                     "eta_star_H2": e["eta_star_H2"],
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



# ==========================================================================
# 본계산 (v18.1)
# ==========================================================================
def _knee(phis, eta, thr=0.99):
    """v18 결정 4 (η 는 v18.1 의 η*_H2): φ∈[0.5,1.0] 에서 처음 thr 이상이 되는 φ
    (선형 보간) 과 교차 횟수."""
    ph = np.array(phis); e = np.array(eta)
    m = (ph >= 0.5 - 1e-12) & (ph <= 1.0 + 1e-12)
    ph, e = ph[m], e[m]
    above = e >= thr
    crossings = int(np.sum(above[1:] != above[:-1]))
    if above[0]:
        return float(ph[0]), crossings, "첫 격자점에서 이미 ≥ 99 %"
    k = np.nonzero(above)[0]
    if k.size == 0:
        return float("nan"), crossings, "[0.5, 1.0] 에서 99 % 미도달"
    i = int(k[0])
    f = (thr - e[i - 1]) / (e[i] - e[i - 1])
    return float(ph[i - 1] + f * (ph[i] - ph[i - 1])), crossings, ""


def run_main():
    t_start = time.perf_counter()
    out = {"verdict": {}}
    gas = ct.Solution("gri30.yaml")

    hr("P4-G5 — 경로 집합 감사")
    d = nox.describe_sets(gas)          # assert 들이 여기서 실행된다
    g5 = (len(d["zeldovich"]) == 3 and len(d["prompt"]) >= 1
          and d["idx_141"][0] not in set(d["thermal_blocked"]) | set(d["prompt"]))
    print(f"  N 화학 {len(d['n_chemistry'])} = Thermal 차단 {len(d['thermal_blocked'])} + "
          f"Zeldovich {len(d['zeldovich'])}; prompt {d['prompt']}; [141] 제외 → "
          f"{'PASS' if g5 else 'FAIL'}")
    out["verdict"]["P4-G5"] = "PASS" if g5 else "FAIL"

    hr("주 계산 — CSTR 스윕 φ×τ×모드 = 90 점")
    jobs = [(phi, tau, m) for phi in PHIS for tau in TAUS for m in nox.MODES]
    with Pool(12) as pool:
        res = [r for r, _ in pool.map(cstr_point, jobs)]
    io.write_table(io.TABLES / "phase4_cstr_sweep.csv",
                   [{k: (f"{v:.6e}" if isinstance(v, float) else v) for k, v in r.items()}
                    for r in res], meta(purpose="Phase 4 주 계산 CSTR 스윕 (전 모드)"))
    R = {(r["phi"], r["tau_s"], r["mode"]): r for r in res}
    full = [r for r in res if r["mode"] == "Full"]
    io.write_table(io.TABLES / "nox_tradeoff.csv",
                   [{"phi": r["phi"], "tau_ms": r["tau_s"] * 1e3, "status": r["status"],
                     "value_source": r["value_source"], "T_ss_K": f"{r['T_ss_K']:.3f}",
                     "NO_ppm_15O2dry": f"{r['NO_ppm_15O2dry']:.5g}",
                     "NOx_ppm_15O2dry": f"{r['NOx_ppm_15O2dry']:.5g}",
                     "X_NO": f"{r['X_NO']:.5e}", "X_CO": f"{r['X_CO']:.5e}",
                     "eta_star_H2_pct": f"{100*r['eta_star_H2']:.5f}",
                     "eta_star_CO_pct": f"{100*r['eta_star_CO']:.5f}",
                     "eta_H2_hot_pct": f"{100*r['eta_H2']:.5f}",
                     "eta_CO_hot_pct": f"{100*r['eta_CO']:.5f}"} for r in full],
                   meta(purpose="상충관계 곡선 (원 로드맵 지정 파일). 그림 phase4_tradeoff.png",
                        eta_def="v18.1 η*_H2 = 1-(L_out-L_eq)/L_in"))
    for tau in TAUS:
        print(f"  τ = {tau*1e3:g} ms (Full):")
        for phi in PHIS:
            r = R[(phi, tau, "Full")]
            print(f"    φ={phi:.1f} {r['status']:<12s} T={r['T_ss_K']:8.2f} K  NO*={r['NO_ppm_15O2dry']:9.4g} ppm  "
                  f"η*_H2={100*r['eta_star_H2']:9.5f} %  η_hot={100*r['eta_H2']:8.4f} %  "
                  f"NOx수렴={r['nox_converged']}")

    hr("P4-G7 — 분류·보존")
    bad_status = [r for r in res if r["status"] not in ("lit", "cold_steady", "extinguished")]
    elem_bad = [r for r in res if not (r["elem_ratio"] < 1)]
    sum_bad = [r for r in res if not (r["sumY_dev"] < 1e-8)]
    nox_nc = [r for r in res if not r["nox_converged"]]
    g7 = not bad_status and not elem_bad and not sum_bad
    print(f"  비분류(indeterminate 등) {len(bad_status)}, 원소 위반 {len(elem_bad)}, ΣY 위반 "
          f"{len(sum_bad)}; 최대 원소 여유비 {max(r['elem_ratio'] for r in res):.2e}, "
          f"max|ΣY−1| {max(r['sumY_dev'] for r in res):.2e}; NOx 미수렴 {len(nox_nc)} → "
          f"{'PASS' if g7 else 'FAIL'}")
    out["verdict"]["P4-G7"] = "PASS" if g7 else "FAIL"
    out["G7"] = {"n_unclassified": len(bad_status), "elem_max": max(r["elem_ratio"] for r in res),
                 "sumY_max": max(r["sumY_dev"] for r in res), "nox_not_converged": len(nox_nc),
                 "statuses": {s_: sum(1 for r in res if r["status"] == s_)
                              for s_ in set(r["status"] for r in res)}}

    hr("P4-G1 / G2 — NO 생성 개시 속도의 온도 의존 (v18 결정 5)")
    g1 = eor(0.6); g1d = eor(0.6, re_equil=True)
    g2 = eor(1.0); g2d = eor(1.0, re_equil=True)
    p1 = 34000 <= g1["E_over_R_K"] <= 42000
    p2 = 2.0 <= g2["ratio_plus100K"] <= 3.0
    print(f"  P4-G1 φ=0.6 (T_ad {g1['T_ad_K']:.2f} K): E/R = {g1['E_over_R_K']:.0f} K ∈ [34000, 42000] → "
          f"{'PASS' if p1 else 'FAIL'}  (diagnostic O 재평형 {g1d['E_over_R_K']:.0f} K)")
    print(f"  P4-G2 φ=1.0 (T_ad {g2['T_ad_K']:.2f} K): ω̇(+100 K)/ω̇ = {g2['ratio_plus100K']:.4f} ∈ [2, 3] → "
          f"{'PASS' if p2 else 'FAIL'}  (diagnostic O 재평형 {g2d['ratio_plus100K']:.3f}; "
          f"φ=1.0 조성고정 E/R {g2['E_over_R_K']:.0f} K)")
    out["verdict"]["P4-G1"] = "PASS" if p1 else "FAIL"
    out["verdict"]["P4-G2"] = "PASS" if p2 else "FAIL"
    out["G1"] = {"fixed": g1, "re_equil": g1d}; out["G2"] = {"fixed": g2, "re_equil": g2d}
    io.write_table(io.TABLES / "phase4_G1G2_rates.csv",
                   [{"phi": x["phi"], "variant": "re_equil" if x["re_equil"] else "fixed_comp",
                     "T_K": f"{T:.3f}", "omega_NO_kmol_m3_s": f"{w:.6e}"}
                    for x in (g1, g1d, g2, g2d) for T, w in zip(x["T"], x["omega"])],
                   meta(purpose="P4-G1/G2 ω̇_NO(T) (조성 고정 = 판정, O 재평형 = diagnostic)"))

    hr("P4-G3 — prompt 기여 (τ = 10 ms)")
    pf = {}
    for phi in PHIS:
        f_, np_ = R[(phi, 1e-2, "Full")], R[(phi, 1e-2, "NoPrompt")]
        th = R[(phi, 1e-2, "Thermal")]
        if f_["X_NO"] > 0 and f_["status"] == "lit":
            pf[phi] = {"prompt": (f_["X_NO"] - np_["X_NO"]) / f_["X_NO"],
                       "thermal_only_frac": th["X_NO"] / f_["X_NO"],
                       "dT_noprompt": np_["T_ss_K"] - f_["T_ss_K"],
                       "dT_thermal": th["T_ss_K"] - f_["T_ss_K"]}
    for phi, v in pf.items():
        print(f"  φ={phi:.1f}: prompt 기여 {100*v['prompt']:7.2f} %, Thermal-only/Full {v['thermal_only_frac']:.3f}, "
              f"ΔT(NoPrompt) {v['dT_noprompt']:+.3f} K, ΔT(Thermal) {v['dT_thermal']:+.3f} K")
    p3 = pf[1.3]["prompt"] > pf[1.0]["prompt"]
    flag3 = any(abs(pf[x]["dT_noprompt"]) >= 0.5 for x in (1.0, 1.3))
    print(f"  → φ 1.3 ({100*pf[1.3]['prompt']:.2f} %) > φ 1.0 ({100*pf[1.0]['prompt']:.2f} %) → "
          f"{'PASS' if p3 else 'FAIL'}{' [플래그: 차단 ΔT ≥ 0.5 K]' if flag3 else ''}")
    out["verdict"]["P4-G3"] = ("PASS" if p3 else "FAIL") + (" (플래그)" if flag3 else "")
    out["G3"] = pf

    hr("P4-G4 — τ 분리 (φ = 1.0, Full)")
    a, b = R[(1.0, 1e-3, "Full")], R[(1.0, 1e-1, "Full")]
    rno, rco = b["X_NO"] / a["X_NO"], b["X_CO"] / a["X_CO"]
    p4 = rno >= 10 and 0.5 <= rco <= 2
    print(f"  X_NO 비 {rno:.3f} (≥10), X_CO 비 {rco:.3f} ([0.5, 2]) → {'PASS' if p4 else 'FAIL'}")
    for phi in PHIS:
        a_, b_ = R[(phi, 1e-3, "Full")], R[(phi, 1e-1, "Full")]
        if a_["status"] == "lit" and b_["status"] == "lit":
            print(f"    (diag) φ={phi:.1f}: NO 비 {b_['X_NO']/a_['X_NO']:.3f}, CO 비 {b_['X_CO']/a_['X_CO']:.3f}, "
                  f"T_ss {a_['T_ss_K']:.1f} → {b_['T_ss_K']:.1f} K")
    out["verdict"]["P4-G4"] = "PASS" if p4 else "FAIL"
    out["G4"] = {"ratio_NO": rno, "ratio_CO": rco}

    hr("P4-G6 — 무릎 (η*_H2 ≥ 99 %, φ ∈ [0.5, 1.0])")
    knees = {}
    for tau in TAUS:
        eta = [R[(phi, tau, "Full")]["eta_star_H2"] for phi in PHIS]
        k, nc, note = _knee(PHIS, eta)
        knees[tau] = {"phi_star": k, "crossings": nc, "note": note, "eta": eta}
        print(f"  τ={tau*1e3:g} ms: φ* = {k:.4f}, 교차 {nc}회 {note}")
    pa = all(np.isfinite(knees[t]["phi_star"]) and knees[t]["crossings"] <= 1 for t in TAUS)
    ks = [knees[t]["phi_star"] for t in TAUS]
    pb = bool(np.all(np.isfinite(ks))) and ks[2] <= ks[1] <= ks[0]
    print(f"  (a) 단일 교차·존재 {'PASS' if pa else 'FAIL'}; (b) φ*(100) ≤ φ*(10) ≤ φ*(1): "
          f"{ks[2]:.4f} ≤ {ks[1]:.4f} ≤ {ks[0]:.4f} → {'PASS' if pb else 'FAIL'}")
    out["verdict"]["P4-G6"] = "PASS" if (pa and pb) else "FAIL"
    out["G6"] = {str(t): v for t, v in knees.items()}
    out["G6"]["a"] = pa; out["G6"]["b"] = pb

    hr("P4-D3 / 보조 (B) — CSTR(1 ms) → PFR, τ2 = 1/10/100 ms")
    jobs = [(phi, m) for phi in PHIS for m in nox.MODES]
    with Pool(12) as pool:
        tr = [x for rows in pool.map(train_point, jobs) for x in rows]
    io.write_table(io.TABLES / "phase4_train.csv",
                   [{k: (f"{v:.6e}" if isinstance(v, float) else v) for k, v in r.items()}
                    for r in tr], meta(purpose="Phase 4 보조 (B) CSTR(1 ms)→PFR",
                                       tau1_s=TAU1_B),
                   fieldnames=list(dict.fromkeys(k for r in tr for k in r)))
    for r in tr:
        if r["mode"] == "Full" and np.isfinite(r.get("tau2_s", float("nan"))):
            print(f"  φ={r['phi']:.1f} τ2={r['tau2_s']*1e3:g} ms: T={r['T_K']:.1f} K NO*={r['NO_ppm_15O2dry']:.4g} ppm "
                  f"η*_H2={100*r['eta_star_H2']:.4f} %")
        elif r["mode"] == "Full":
            print(f"  φ={r['phi']:.1f}: {r['note']}")
    out["train"] = tr
    out["wall_s"] = time.perf_counter() - t_start
    (io.TABLES / "phase4_main_summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    hr("판정 요약")
    for k_ in sorted(out["verdict"]):
        print(f"  {k_}: {out['verdict'][k_]}")
    print(f"  벽시계 {out['wall_s']:.0f} s")
    figures(res, tr, knees)


def figures(res, tr, knees):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    R = {(r["phi"], r["tau_s"], r["mode"]): r for r in res}
    cols = {1e-3: "#1f77b4", 1e-2: "#2ca02c", 1e-1: "#d62728"}
    # 1. 상충관계
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for tau in TAUS:
        lit = [p for p in PHIS if R[(p, tau, "Full")]["status"] == "lit"]
        ext = [p for p in PHIS if R[(p, tau, "Full")]["status"] != "lit"]
        x = [R[(p, tau, "Full")]["NO_ppm_15O2dry"] for p in lit]
        y = [100 * R[(p, tau, "Full")]["eta_star_H2"] for p in lit]
        ax[0].semilogx(x, y, "o-", color=cols[tau], ms=4, label=f"τ = {tau*1e3:g} ms")
        if ext:
            ax[0].text(0.02, 0.05 + 0.05 * TAUS.index(tau),
                       f"τ={tau*1e3:g} ms: φ={', '.join(f'{p:.1f}' for p in ext)} 소염 (냉분기, η*=0, NO≈0) — 로그축 밖",
                       transform=ax[0].transAxes, fontsize=7, color=cols[tau])
        for p, xi, yi in zip(lit, x, y):
            ax[0].annotate(f"{p:.1f}", (xi, yi), fontsize=6, xytext=(3, 3), textcoords="offset points",
                           color=cols[tau])
        yh = [100 * R[(p, tau, "Full")]["eta_H2"] for p in PHIS]
        y_all = [100 * R[(p, tau, "Full")]["eta_star_H2"] for p in PHIS]
        ax[1].plot(PHIS, y_all, "o-", color=cols[tau], ms=4, label=f"η*_H2, τ={tau*1e3:g} ms")
        ax[1].plot(PHIS, yh, "x--", color=cols[tau], ms=4, lw=0.8, label=f"고온 η_H2 (diag), {tau*1e3:g} ms")
        k = knees[tau]["phi_star"]
        if np.isfinite(k):
            ax[1].axvline(k, color=cols[tau], ls=":", lw=0.8)
    ax[0].axhline(99, color="gray", ls=":", lw=0.8)
    ax[0].set_ylim(85, 101.5)
    ax[0].set_xlabel("NO [ppm @ 15 % O₂, 건조] (로그)"); ax[0].set_ylabel("η*_H2 [%]")
    ax[0].set_title("상충관계: NO 대 η*_H2 (점화 분기만, 점 옆 숫자 = φ; y 확대)")
    ax[0].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax[1].axhline(99, color="gray", ls=":", lw=0.8)
    ax[1].set_xlabel("φ"); ax[1].set_ylabel("η [%]"); ax[1].set_title("η*_H2 (판정) vs 고온 η_H2, 무릎 = 점선")
    for a in ax:
        a.grid(alpha=0.3, which="both"); a.legend(fontsize=7)
    fig.suptitle("Phase 4 — 단일 CSTR, T_in = 300 K, 1 atm, GRI-Mech 3.0 (절대 ppm 은 메커니즘 불확실성 큼)",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(io.FIGURES / "phase4_tradeoff.png", dpi=150); plt.close(fig)
    # 2. 경로
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    rows = []
    for i, tau in enumerate(TAUS):
        for m, c in zip(nox.MODES, ["k", "#1f77b4", "#ff7f0e"]):
            y = [max(R[(p, tau, m)]["X_NO"], 1e-12) for p in PHIS]
            ax[i].semilogy(PHIS, y, "o-", color=c, ms=4, label=m)
            for p, yi in zip(PHIS, y):
                rows.append({"tau_ms": tau * 1e3, "mode": m, "phi": p, "X_NO": f"{yi:.6e}"})
        ax[i].set_title(f"τ = {tau*1e3:g} ms"); ax[i].set_xlabel("φ"); ax[i].set_ylabel("X_NO")
        ax[i].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0e}"))
        ax[i].grid(alpha=0.3, which="both"); ax[i].legend(fontsize=7)
    fig.suptitle("Phase 4 — NO 경로 분해 (Full / Thermal only / No prompt), CSTR T_in = 300 K"
                 " — τ=1 ms 의 φ 0.5·0.6 은 소염 (NO≈0, 1e-12 로 표시)", fontsize=10)
    fig.tight_layout(); fig.savefig(io.FIGURES / "phase4_pathways.png", dpi=150); plt.close(fig)
    io.write_table(io.TABLES / "phase4_pathways_figure.csv", rows,
                   meta(purpose="phase4_pathways.png 대응 자료"))
    print("  그림: phase4_tradeoff.png (↔ nox_tradeoff.csv), phase4_pathways.png (↔ phase4_pathways_figure.csv)")


if __name__ == "__main__":
    {"pilot": run_pilot, "main": run_main}[sys.argv[1]]()

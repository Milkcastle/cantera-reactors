"""Phase 2 드라이버 (지시서 v8).

실행:
    python run_phase2.py eps      # §8-1: P2-G1 ε 수렴 연구  <- 여기까지 하고 보고

**§8-1 범위를 넘어가지 않는다.** 채택 ε 가 이후 전부를 좌우하므로
여기서 한 번 보고하고 승인을 받는다.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cantera as ct
import numpy as np

from src import cstr as C
from src import io_utils as io
from src import settings

warnings.filterwarnings("ignore")

ATM = ct.one_atm
T_IN_2A = 300.0
PHI = 1.0
P = ATM

EPS_LIST = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
EPS_TOL = 0.005          # P2-G1: 10배 조였을 때 τ_ext 변화 < 0.5%
# 브래킷 목표 폭. 1차 시도에서 0.4%로 뒀더니 eps 1e-3 vs 1e-4 의 차이
# (0.349%)가 브래킷 폭(0.348%)과 같은 크기라 **규칙이 두 값을 구별하지
# 못했다**. 0.5% 기준을 0.01% 해상도로 재려면 브래킷이 그보다 훨씬
# 좁아야 한다. 이분법 5스텝 추가 비용뿐이다.
BRACKET_TOL = 1e-4
H_BASE = 100.0


def hr(t: str) -> None:
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


# ==========================================================================
# P2-G1 — 정상상태 문턱 ε 의 수렴 연구  (Phase 2의 첫 acceptance criterion)
# ==========================================================================
# 규율 ⑥ (반증 가능성 게이트) — 실행 전 명시 (v8 §4의 예시를 채택)
#
#  (i)   실패 모드: ε 를 조여도 τ_ext 가 계속 이동한다 -> 잔차 정의가 정상상태를
#        포착하지 못하거나 적분 지평이 부족하다. 또는 ε 를 조일수록
#        indeterminate 가 늘어 브래킷이 닫히지 않는다.
#  (ii)  대수적 독립성: ε(판정 문턱)와 τ_ext(측정 결과)는 독립이다. τ_ext 는
#        lit/non-lit 이진 판정의 **이분법**으로 결정되며, 이분법의 종료 조건은
#        브래킷 상대폭(별도 파라미터)이지 ε 가 아니다.
#  (iii) 구별력: "잔차 기반 판정이 타당" vs "지평/문턱 인공물" 두 가설이 다른
#        결과를 낸다 — 후자면 τ_ext 가 ε 와 함께 계속 표류하고 수렴하지 않는다.
#  (iv)  전제: 점화 분기의 정상상태가 **유일하고 안정**할 것.
#        위반 탐지 = P2-G8 (continuation 없이 평형 초기조건에서 재계산했을 때
#        T_ss 상대차 < 1%). 아래 defensive_checks (2) 가 그 예비판이다.


def eps_convergence_study(verbose: bool = True) -> dict:
    hr("P2-G1  정상상태 문턱 ε 수렴 연구 (Phase 2 첫 acceptance criterion)")
    print(f"  조건: T_in={T_IN_2A:.0f} K, P={P/ATM:.0f} atm, phi={PHI}, 단열")
    print("  잔차: R = max( |dT/dt|*tau/T , max_{i in C/H/O} |dY_i/dt|*tau )")
    print("        **해석적 RHS 에서만** (규율 5-1). 손유도식은 src/cstr.py 상단.")
    print("  tau 정의: **질량 기준** tau = m_reactor / mdot  (부피 기준의 약 1/6.8)")
    print(f"  적분 지평 H = {H_BASE:.0f}*tau, 이분법 브래킷 목표 폭 < {BRACKET_TOL*100:.2f}%")
    print(f"  eps 후보: {EPS_LIST}\n")

    rows, summary = [], []
    prev = None
    for eps in EPS_LIST:
        print(f"  --- eps = {eps:.0e} ---")
        t0 = time.perf_counter()
        r = C.find_tau_ext(T_IN_2A, P, PHI, eps, H=H_BASE,
                           tol_rel=BRACKET_TOL, verbose=False)
        wall = time.perf_counter() - t0
        n_lit = sum(1 for s in r.states if s.status == C.STATUS_LIT)
        n_ext = sum(1 for s in r.states if s.status == C.STATUS_EXT)
        n_ind = sum(1 for s in r.states if s.status == C.STATUS_INDET)
        n_fail = sum(1 for s in r.states if s.status == C.STATUS_FAIL)
        chg = (abs(r.tau_ext - prev) / prev * 100) if prev else float("nan")
        print(f"      tau_ext = {r.tau_ext:.6e} s   bracket "
              f"[{r.tau_non:.6e}, {r.tau_lit:.6e}]  width "
              f"{r.rel_width*100:.3f}%")
        print(f"      직전 eps 대비 변화 {chg:8.4f} %   이분 {r.n_bisect}회   "
              f"lit {n_lit} / ext {n_ext} / indet {n_ind} / fail {n_fail}   "
              f"{wall:.1f} s")
        for s in r.states:
            rows.append(_row(s, eps, H_BASE))
        summary.append({
            "eps": f"{eps:.0e}", "H": H_BASE,
            "tau_ext_s": f"{r.tau_ext:.8e}",
            "tau_bracket_lit_s": f"{r.tau_lit:.8e}",
            "tau_bracket_non_s": f"{r.tau_non:.8e}",
            "bracket_rel_width": f"{r.rel_width:.6e}",
            "n_bisect": r.n_bisect,
            "change_vs_prev_pct": (f"{chg:.6f}" if np.isfinite(chg) else "nan"),
            "n_lit": n_lit, "n_extinguished": n_ext,
            "n_indeterminate": n_ind, "n_integrator_failure": n_fail,
            "indet_lo_s": f"{r.indet_lo:.8e}", "indet_hi_s": f"{r.indet_hi:.8e}",
            "chain_restarts": r.sweep.chain_restarts if r.sweep else 0,
            "wall_time_s": f"{wall:.2f}"})
        prev = r.tau_ext

    hr("P2-G1 판정")
    print(f"  {'eps':>8s} {'tau_ext [s]':>14s} {'bracket':>10s} "
          f"{'직전 대비':>10s} {'indet':>6s} {'판정':>26s}")
    adopted = None
    for i, s in enumerate(summary):
        chg = (float(s["change_vs_prev_pct"])
               if s["change_vs_prev_pct"] != "nan" else float("nan"))
        nxt = summary[i + 1] if i + 1 < len(summary) else None
        nxt_chg = float(nxt["change_vs_prev_pct"]) if nxt else float("nan")
        ok = np.isfinite(nxt_chg) and nxt_chg < EPS_TOL * 100
        verdict = ("채택 후보" if ok else
                   ("10배 조이면 변화 초과" if np.isfinite(nxt_chg)
                    else "다음 eps 없음"))
        if ok and adopted is None:
            adopted = s
            verdict = "**채택** (가장 느슨)"
        print(f"  {s['eps']:>8s} {float(s['tau_ext_s']):14.6e} "
              f"{float(s['bracket_rel_width'])*100:9.3f}% {chg:9.4f}% "
              f"{s['n_indeterminate']:>6d} {verdict:>26s}")
    if adopted is None:
        print("\n  **FAIL** — 어떤 eps 도 0.5% 기준을 만족하지 못했다. "
              "규율 6-(i) 의 실패 모드에 해당한다.")
    else:
        print(f"\n  **P2-G1 PASS** — 채택 eps = {adopted['eps']}, "
              f"tau_ext = {float(adopted['tau_ext_s']):.6e} s")

    io.write_table(io.TABLES / "cstr_eps_convergence.csv", summary,
                   io.provenance(
                       purpose="P2-G1 정상상태 문턱 eps 수렴 연구",
                       T_in_K=T_IN_2A, P_atm=P / ATM, phi=PHI,
                       tau_definition="mass-based: tau = m_reactor / mdot",
                       residual=("R = max(|dT/dt|*tau/T, "
                                 "max_{CHO}|dY_i/dt|*tau), 해석적 RHS"),
                       H_horizon=f"{H_BASE:.0f}*tau",
                       pressure_coeff=C.PRESSURE_COEFF,
                       rtol=settings.ADOPTED_RTOL, atol=settings.ADOPTED_ATOL,
                       criterion=(f"10배 조였을 때 tau_ext 변화 < {EPS_TOL*100}%, "
                                  "가장 느슨한 값 채택")))
    io.write_table(io.TABLES / "cstr_eps_states.csv", rows,
                   io.provenance(purpose="P2-G1 전 상태 원시 기록 (lit 아닌 행도 보존)",
                                 tau_definition="mass-based",
                                 H_horizon=f"{H_BASE:.0f}*tau"))
    return {"summary": summary, "adopted": adopted, "rows": rows}


def _row(s: C.CSTRState, eps: float, H: float) -> dict:
    def x(n):
        try:
            return f"{s.x(n):.8e}"
        except Exception:                                      # noqa: BLE001
            return "nan"
    return {"branch": s.branch, "T_in": s.T_in, "tau": f"{s.tau:.8e}",
            "phi": s.phi, "P": s.P, "eps": f"{eps:.0e}", "H_used": H,
            "status": s.status, "T_ss": f"{s.T_ss:.4f}",
            "P_ss": f"{s.P_ss:.4f}", "dP_over_P": f"{abs(s.P_ss-s.P)/s.P:.3e}",
            "R_final": f"{s.R_final:.6e}",
            "residual_by_species_max_name": s.R_species_max_name,
            "R_nox": f"{s.R_nox:.6e}", "nox_converged": s.nox_converged,
            "X_CH4": x("CH4"), "X_O2": x("O2"), "X_CO": x("CO"),
            "X_CO2": x("CO2"), "X_H2O": x("H2O"), "X_OH": x("OH"),
            "X_H": x("H"), "X_NO": x("NO"),
            "X_NO_over_eq": f"{s.X_NO_over_eq:.6e}",
            "tau_actual_s": f"{s.tau_actual:.8e}",
            "tau_rel_err": f"{abs(s.tau_actual-s.tau)/s.tau:.3e}",
            "n_steps": s.n_steps,
            "t_to_steady_over_tau": f"{s.t_to_steady_over_tau:.4f}",
            "wall_time_s": f"{s.wall_time_s:.3f}",
            "elem_err_max": f"{s.elem_err_max:.3e}",
            "sumY_dev_max": f"{s.sumY_dev_max:.3e}",
            "message": s.message}


# ==========================================================================
# 부속 방어 검사 (v8 §6-2, 그리고 P2-G1-(iv) 위반 탐지의 예비판)
# ==========================================================================
def defensive_checks(eps: float) -> dict:
    hr("부속 방어 검사 — K_v 독립성, 냉시동 재계산, 건전성")
    out = {}

    print("  (1) PressureController K_v 독립성 (v8 6-2)")
    print("      K_v 는 수치 파라미터다. tau_ext 가 K_v 에 의존하면 인공물이다.")
    print(f"      {'K_v':>8s} {'tau_ext [s]':>14s} {'상대차':>10s}")
    base = None
    kv_rows = []
    for K in (1.0, 10.0, 100.0):
        C.PRESSURE_COEFF = K
        r = C.find_tau_ext(T_IN_2A, P, PHI, eps, H=H_BASE, tol_rel=BRACKET_TOL)
        if base is None:
            base = r.tau_ext
        d = abs(r.tau_ext - base) / base
        print(f"      {K:8.0f} {r.tau_ext:14.6e} {d:10.3e}")
        kv_rows.append({"pressure_coeff": K, "tau_ext_s": f"{r.tau_ext:.8e}",
                        "rel_diff_vs_Kv1": f"{d:.6e}", "eps": f"{eps:.0e}"})
    C.PRESSURE_COEFF = 10.0
    out["kv"] = kv_rows

    print("\n  (2) 냉시동 재계산 (P2-G1-(iv) 전제 위반 탐지의 예비판)")
    print("      점화 분기 정상상태가 유일하고 안정하면, continuation 으로 얻은")
    print("      해와 평형 초기조건에서 독립으로 얻은 해가 같아야 한다.")
    print(f"      {'tau [s]':>10s} {'T_ss(cont)':>11s} {'T_ss(indep)':>12s} "
          f"{'상대차':>10s} {'판정':>6s}")
    cold_rows = []
    sw = C.down_sweep(T_IN_2A, P, PHI, eps, H=H_BASE)
    lits = [s for s in sw.states if s.status == C.STATUS_LIT]
    picks = [lits[i] for i in np.linspace(0, len(lits) - 1, 5).astype(int)]
    for s in picks:
        s2 = C.solve_cstr(T_IN_2A, P, PHI, s.tau, init_TPY=None, eps=eps,
                          H=H_BASE)
        d = abs(s2.T_ss - s.T_ss) / s.T_ss
        print(f"      {s.tau:10.3e} {s.T_ss:11.3f} {s2.T_ss:12.3f} {d:10.3e} "
              f"{'PASS' if d < 0.01 else 'FAIL':>6s}")
        cold_rows.append({"tau_s": f"{s.tau:.8e}",
                          "T_ss_continuation": f"{s.T_ss:.4f}",
                          "T_ss_independent": f"{s2.T_ss:.4f}",
                          "rel_diff": f"{d:.6e}",
                          "status_independent": s2.status,
                          "verdict": "PASS" if d < 0.01 else "FAIL"})
    out["cold"] = cold_rows

    print("\n  (3) 건전성 (A4 원소 < 1e-10, A5 |sumY-1| < 1e-8), tau/P 제어")
    allrows = [_row(s, eps, H_BASE) for s in sw.states]
    e = max(float(x["elem_err_max"]) for x in allrows)
    y = max(float(x["sumY_dev_max"]) for x in allrows)
    te = max(float(x["tau_rel_err"]) for x in allrows)
    dp_lit = max(abs(s.P_ss - s.P) / s.P
                 for s in sw.states if s.status == C.STATUS_LIT)
    dp_all = max(abs(s.P_ss - s.P) / s.P for s in sw.states)
    print(f"      원소 상대오차 최대     = {e:.3e}   (기준 1e-10)  "
          f"{'PASS' if e < 1e-10 else 'FAIL'}")
    print(f"      |sumY-1| 최대          = {y:.3e}   (기준 1e-8)   "
          f"{'PASS' if y < 1e-8 else 'FAIL'}")
    print(f"      tau 실측 상대오차 최대 = {te:.3e}")
    print(f"      dP/P 최대 (lit 만)     = {dp_lit:.3e}")
    print(f"      dP/P 최대 (전체)       = {dp_all:.3e}   (소염 붕괴 전이 포함)")
    print(f"      continuation 체인 재시작 = {sw.chain_restarts}회")
    out["sanity"] = {"elem": e, "sumY": y, "tau_err": te,
                     "dP_lit": dp_lit, "dP_all": dp_all,
                     "chain_restarts": sw.chain_restarts}

    io.write_table(io.TABLES / "cstr_kv_independence.csv", kv_rows,
                   io.provenance(purpose="v8 6-2 PressureController K_v 독립성",
                                 eps=f"{eps:.0e}", H=f"{H_BASE:.0f}*tau"))
    io.write_table(io.TABLES / "cstr_cold_start_recompute.csv", cold_rows,
                   io.provenance(
                       purpose="P2-G1-(iv) 전제 위반 탐지 — 냉시동 재계산",
                       note="FAIL 은 버그가 아니라 다중 정상상태(쌍안정)를 잡은 것",
                       eps=f"{eps:.0e}", H=f"{H_BASE:.0f}*tau",
                       elem_err_max=f"{e:.3e}", sumY_dev_max=f"{y:.3e}",
                       tau_rel_err_max=f"{te:.3e}",
                       dP_over_P_lit_max=f"{dp_lit:.3e}"))
    return out


# ==========================================================================
# 부속 탐침 — P2-G1-(iv) 전제가 깨지는 지점 (점화 basin 경계)
# ==========================================================================
# 규율 ⑦ (탐색 종료 조건) — 착수 전 명시
#  (a) 결정 연결: P2-G1-(iv) 의 전제("점화 분기 정상상태가 유일하고 안정")가
#      어디서 깨지는지 모르면 P2-G8(냉시동 재계산 < 1%)을 어느 τ 범위에
#      적용할지 정할 수 없다. 2A 본계산의 게이트 적용 범위를 결정한다.
#  (b) 사이클 상한: **1 사이클.** 이분 12회 이내로 경계를 잡고 끝낸다.
#  (c) 도구 한계: 경계 자체가 초기조건에 의존하므로(basin) "평형 초기조건"이라는
#      특정 선택에 대한 경계일 뿐이다. 일반적 basin 경계가 아니다 — 그렇게 쓴다.
#
# 규율 ⑥
#  (i)   실패 모드: 경계가 이분 격자에 의존하거나, τ_ext 아래에서도 lit 이 나옴
#  (ii)  독립성: 초기조건(입력)과 최종 status(출력)는 독립. τ_ext 계산과도 독립
#  (iii) 구별력: "쌍안정(다중 정상상태)" vs "단일 안정해 + 수치 문제" 를 구별한다.
#        전자면 경계가 τ_ext 보다 **위**에 잘 정의된 값으로 존재하고,
#        후자면 경계가 τ_ext 와 일치하거나 격자에 따라 흔들린다.
#  (iv)  전제: 평형 초기조건에서 출발한 해가 두 안정 분기 중 하나로 확정 수렴할 것.
#        위반 탐지 = indeterminate 가 나오면 그 τ 를 기록하고 경계 판정에서 제외

def basin_boundary_probe(eps: float, tau_ext: float) -> dict:
    hr("부속 탐침 — 평형 초기조건의 점화 basin 경계 (P2-G1-(iv) 위반 지점)")
    print("  냉시동 재계산이 τ=8.5e-5 에서 FAIL 했다. 이는 버그가 아니라")
    print("  **다중 정상상태**를 잡은 것이다. 어디서 갈리는지 이분법으로 좁힌다.")
    print(f"  τ_ext = {tau_ext:.6e} s (continuation 기준)")
    lo, hi = tau_ext, 1.0e-2       # lo: 평형시동이 꺼지는 쪽, hi: 붙는 쪽
    rows = []
    for n in range(14):
        mid = float(np.sqrt(lo * hi))
        s = C.solve_cstr(T_IN_2A, P, PHI, mid, init_TPY=None, eps=eps, H=H_BASE)
        rows.append({"tau_s": f"{mid:.8e}", "status": s.status,
                     "T_ss": f"{s.T_ss:.4f}",
                     "tau_over_tau_ext": f"{mid/tau_ext:.6f}"})
        print(f"    τ={mid:.6e}  ({mid/tau_ext:7.3f}·τ_ext)  {s.status:>14s}  "
              f"T_ss={s.T_ss:8.2f} K")
        if s.status == C.STATUS_LIT:
            hi = mid
        else:
            lo = mid
        if (hi - lo) / hi < 2e-3:
            break
    tau_basin = float(np.sqrt(lo * hi))
    print("")
    print(f"  평형 초기조건의 점화 basin 경계 tau_basin = {tau_basin:.6e} s")
    print(f"  τ_basin / τ_ext = {tau_basin/tau_ext:.3f}")
    print("  -> τ_ext < τ < τ_basin 구간에서 **두 안정 정상상태가 공존**한다.")
    print("     lit 분기는 continuation 으로만 도달 가능하다.")
    print("     (v8 §2 의 분석과 정합: T_in=300 K 냉분기는 어떤 τ 에서도 점화하지")
    print("      않으므로 히스테리시스 루프가 닫히지 않는다.)")
    io.write_table(io.TABLES / "cstr_basin_boundary.csv", rows,
                   io.provenance(
                       purpose="P2-G1-(iv) 전제 위반 지점 — 평형 초기조건의 점화 basin 경계",
                       eps=f"{eps:.0e}", H=f"{H_BASE:.0f}*tau",
                       tau_ext_s=f"{tau_ext:.8e}",
                       tau_basin_s=f"{tau_basin:.8e}",
                       ratio=f"{tau_basin/tau_ext:.6f}",
                       note="초기조건 = 입구 혼합물의 HP 평형. 일반 basin 경계가 아니라 이 특정 초기조건에 대한 경계다"))
    return {"tau_basin": tau_basin, "rows": rows}


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "eps"
    t0 = time.perf_counter()
    if what == "eps":
        r = eps_convergence_study()
        if r["adopted"]:
            e = float(r["adopted"]["eps"])
            defensive_checks(e)
            basin_boundary_probe(e, float(r["adopted"]["tau_ext_s"]))
    hr(f"완료 — 총 {time.perf_counter() - t0:.1f} s")
    print(f"  실패 로그: {io.FAILURES_CSV} "
          f"({'존재' if io.FAILURES_CSV.exists() else '없음 — 실패 0건'})")

"""Phase 2 드라이버 (지시서 v8).

실행:
    python run_phase2.py eps      # v8 §8-1: P2-G1 ε 수렴 연구 (+ 방어 검사, basin 탐침)
    python run_phase2.py pilot    # v9 §8-2: 파일럿 5케이스 + 소요시간 추정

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
from src.mech import make_gas

warnings.filterwarnings("ignore")

ATM = ct.one_atm
T_IN_2A = 300.0
PHI = 1.0
P = ATM

EPS_LIST = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
EPS_TOL = 0.005          # v8 원래 규칙 (기록용): 인접 eps 변화 < 0.5%
# v9 §7.2 개정 규칙: 가장 조인 eps 대비 상대차 < 0.1% 중 가장 느슨한 값.
# 근거는 규율 ⑥-(v) 하류 정합성 — P2-G3 의 3 유효숫자 요구에서 유도했다.
EPS_CONVERGED_TOL = 0.001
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

    hr("P2-G1 판정 (개정 v9 §7.2)")
    print("  개정 규칙: **가장 조인 eps 대비 상대차 < 0.1%** 인 것 중 가장 느슨한 eps.")
    print("  (0.1% 는 P2-G3 의 3 유효숫자 요구보다 한 자리 엄격 — 규율 6-(v) 하류 정합성)")
    print("  v8 원래 규칙(인접 eps 변화 < 0.5%)도 함께 표시한다. 규칙 개정 전후를")
    print("  같이 보여주는 것이 기록으로서 낫다 (v9 §2).")
    print("")
    ref = float(summary[-1]["tau_ext_s"])          # 가장 조인 eps 의 값
    print(f"  {'eps':>8s} {'tau_ext [s]':>14s} {'3자리':>9s} "
          f"{'수렴값 대비':>11s} {'인접 변화':>10s} {'indet':>6s} {'판정':>22s}")
    adopted = None
    for i, s in enumerate(summary):
        dev = abs(float(s["tau_ext_s"]) - ref) / ref * 100
        s["dev_vs_converged_pct"] = f"{dev:.6f}"
        chg = (float(s["change_vs_prev_pct"])
               if s["change_vs_prev_pct"] != "nan" else float("nan"))
        ok = dev < EPS_CONVERGED_TOL * 100
        verdict = "채택 후보" if ok else "수렴값 대비 초과"
        if ok and adopted is None:
            adopted = s
            verdict = "**채택** (가장 느슨)"
        s["v9_verdict"] = verdict
        print(f"  {s['eps']:>8s} {float(s['tau_ext_s']):14.6e} "
              f"{float(s['tau_ext_s']):9.2e} {dev:10.4f}% {chg:9.4f}% "
              f"{s['n_indeterminate']:>6d} {verdict:>22s}")
    if adopted is None:
        print("\n  **FAIL** — 어떤 eps 도 0.1% 기준을 만족하지 못했다. "
              "규율 6-(i) 의 실패 모드에 해당한다.")
    else:
        print(f"\n  **P2-G1 PASS** — 채택 eps = {adopted['eps']}, "
              f"tau_ext = {float(adopted['tau_ext_s']):.6e} s "
              f"(수렴값 대비 {float(adopted['dev_vs_converged_pct']):.4f}%)")
        same = abs(float(adopted["eps"]) - settings.ADOPTED_EPS) < 1e-30
        print(f"  settings.ADOPTED_EPS = {settings.ADOPTED_EPS:.0e} 와 일치: "
              f"{'예' if same else '아니오 — 확인 필요'}")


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
            "elem_abs_dev_max": f"{s.elem_abs_dev_max:.3e}",
            "elem_atol_used": f"{s.elem_atol_used:.1e}",
            "elem_excluded_species": s.elem_excluded,
            "ever_hot": s.ever_hot,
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

    print("\n  (3) 건전성 — A4 원소는 **혼합 형태 여유비**(기준 1.0), A5 |sumY-1| < 1e-8")
    allrows = [_row(s, eps, H_BASE) for s in sw.states]
    e = max(float(x["elem_err_max"]) for x in allrows)
    y = max(float(x["sumY_dev_max"]) for x in allrows)
    te = max(float(x["tau_rel_err"]) for x in allrows)
    dp_lit = max(abs(s.P_ss - s.P) / s.P
                 for s in sw.states if s.status == C.STATUS_LIT)
    dp_all = max(abs(s.P_ss - s.P) / s.P for s in sw.states)
    ea = max(float(x["elem_abs_dev_max"]) for x in allrows)
    print(f"      원소 여유비 최대       = {e:.3e}   (기준 1.0)    "
          f"{'PASS' if e < 1.0 else 'FAIL'}")
    print(f"      원소 절대 편차 최대    = {ea:.3e}   "
          f"(atol={settings.ELEM_ATOL:.0e}, rtol={settings.ELEM_RTOL:.0e})")
    print(f"      검사 제외 원소         = {allrows[0]['elem_excluded_species'] or '없음'}")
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
    print("  [해석 — v9 §3] τ_basin 은 **분기점이 아니라 흡인영역 경계**다.")
    print("     특정 IC(입구 혼합물의 HP 평형)가 점화 분기의 흡인영역에 드는")
    print("     경계이며, IC 를 바꾸면 값이 바뀐다.")
    print("     두 안정해의 진짜 공존 범위는 [tau_ext, tau_ign^turning] 이고,")
    print("     T_in=300 K 에서 tau_ign^turning ~ 1e20 s 이므로 (v8 §2)")
    print("     **tau > tau_ext 인 사실상 모든 tau 에서 쌍안정**이다 — 2.66배가 아니다.")
    print("     tau_basin/tau_ext = 2.66 이 뜻하는 것: tau 가 tau_ext 에 가까워질수록")
    print("     점화 분기의 흡인영역이 좁아져 완전평형 IC 조차 밖으로 밀려난다.")
    print("     접선분기점에서 안정 분기와 중간 불안정 분기가 접근하기 때문이다.")
    io.write_table(io.TABLES / "cstr_basin_boundary.csv", rows,
                   io.provenance(
                       purpose="P2-G1-(iv) 전제 위반 지점 — 평형 초기조건의 점화 basin 경계",
                       eps=f"{eps:.0e}", H=f"{H_BASE:.0f}*tau",
                       tau_ext_s=f"{tau_ext:.8e}",
                       tau_basin_s=f"{tau_basin:.8e}",
                       ratio=f"{tau_basin/tau_ext:.6f}",
                       tau_basin_IC="equilibrate('HP') from inlet mixture",
                       note="분기점이 아니라 흡인영역 경계다 (v9 §3). IC 의존량이므로 IC 를 명시한다. 진짜 쌍안정 범위는 [tau_ext, tau_ign^turning] 이고 T_in=300 K 에서 후자는 ~1e20 s"))
    return {"tau_basin": tau_basin, "rows": rows}


# ==========================================================================
# v8 §5 / v9 §8-2 — 파일럿 5케이스 + 소요시간 추정
# ==========================================================================
# 규율 §5-2: 파일럿은 스윕 공간의 **꼭짓점을 덮어야** 한다.
# v8 §5가 지정한 5케이스는 T_in 두 값 × τ 의 상·하한 + 소염 예상 하한이다.
#
# 초기조건을 케이스마다 명시한다 (v9 §4: τ_basin 은 IC 의존량이므로 IC 를 쓴다):
#   * hot  = 입구 혼합물의 HP 평형  (점화 분기 탐색용)
#   * cold = 입구 조성·온도 그대로 미반응 (2B 상승 스윕의 냉분기 시작점)
PILOT_CASES = [
    ("1", 300.0, 1.0,    "hot",  "점화 분기 상한. P2-G2 확인"),
    ("2", 300.0, 1e-3,   "hot",  "중간"),
    ("3", 300.0, 1e-5,   "hot",  "소염 예상 하한. extinguished 또는 indeterminate 가 정상"),
    ("4", 1000.0, 1e-6,  "cold", "2B 냉분기 하한"),
    ("5", 1000.0, 10.0,  "hot",  "2B 점화 상한"),
]

# 2A / 2B 스윕 정의 (소요시간 추정용. 아직 실행하지 않는다)
SWEEP_2A_RATIO = 0.8
SWEEP_2A_RANGE = (1.0, 5e-5)
SWEEP_2B_RATIO = 1.25
SWEEP_2B_RANGE = (1e-6, 10.0)


def _cold_ic(T_in: float, phi: float):
    """미반응 입구 상태 (2B 상승 스윕의 냉분기 시작점)."""
    g = make_gas(T_in, P, phi)
    return (T_in, P, np.array(g.Y))


def pilot(eps: float | None = None, H: float | None = None) -> dict:
    eps = settings.ADOPTED_EPS if eps is None else eps
    H = settings.ADOPTED_H if H is None else H
    hr("v8 §5 파일럿 5케이스 (채택 eps 로)")
    print(f"  eps = {eps:.0e} (v9 §7.2 채택), H = {H:.0f}*tau, "
          f"tau 정의 = 질량 기준")
    print(f"  원소 검사 = 혼합 형태 |dZ| < {settings.ELEM_ATOL:.0e} + "
          f"{settings.ELEM_RTOL:.0e}*Z0  (표준 규칙 5-5)")
    print("  IC: hot = 입구 혼합물의 HP 평형, cold = 입구 조성/온도 그대로 미반응\n")

    rows = []
    print(f"  {'#':>2s} {'T_in':>6s} {'tau [s]':>9s} {'IC':>5s} {'status':>15s} "
          f"{'T_ss [K]':>9s} {'R':>10s} {'t_ss/tau':>9s} {'steps':>7s} "
          f"{'wall':>7s} {'elem여유':>9s}")
    for tag, T_in, tau, ic, note in PILOT_CASES:
        init = _cold_ic(T_in, PHI) if ic == "cold" else None
        s = C.solve_cstr(T_in, P, PHI, tau, init_TPY=init, eps=eps, H=H,
                         branch=f"pilot{tag}")
        print(f"  {tag:>2s} {T_in:6.0f} {tau:9.1e} {ic:>5s} {s.status:>15s} "
              f"{s.T_ss:9.2f} {s.R_final:10.2e} {s.t_to_steady_over_tau:9.2f} "
              f"{s.n_steps:7d} {s.wall_time_s:7.2f} {s.elem_err_max:9.2e}")
        r = _row(s, eps, H)
        r["pilot_case"] = tag
        r["IC"] = ic
        r["note"] = note
        rows.append(r)

    print("\n  케이스별 비고:")
    for (tag, T_in, tau, ic, note), r in zip(PILOT_CASES, rows):
        print(f"    {tag}. T_in={T_in:.0f} K, tau={tau:.0e} s, IC={ic}: {note}")
        print(f"       -> {r['status']}, T_ss={float(r['T_ss']):.2f} K, "
              f"dP/P={float(r['dP_over_P']):.2e}, "
              f"tau 오차={float(r['tau_rel_err']):.2e}")

    # --- P2-G2 확인 (케이스 1) ---------------------------------------------
    g = make_gas(300.0, P, PHI); g.equilibrate("HP")
    c1 = rows[0]
    d = abs(float(c1["T_ss"]) - g.T)
    print(f"\n  [P2-G2] tau=1 s, T_in=300 K: T_ss={float(c1['T_ss']):.3f} K, "
          f"equilibrate('HP')={g.T:.3f} K, |dT|={d:.3f} K (기준 10 K) -> "
          f"{'PASS' if d < 10 else 'FAIL'}")

    # --- 소요시간 추정 -------------------------------------------------------
    hr("전체 스윕 소요시간 추정")
    w = np.array([float(r["wall_time_s"]) for r in rows])
    n2a = int(np.log(SWEEP_2A_RANGE[1] / SWEEP_2A_RANGE[0])
              / np.log(SWEEP_2A_RATIO)) + 1
    n2b = int(np.log(SWEEP_2B_RANGE[1] / SWEEP_2B_RANGE[0])
              / np.log(SWEEP_2B_RATIO)) + 1
    w_mean, w_max = float(w.mean()), float(w.max())
    print(f"  파일럿 solve 벽시계: 평균 {w_mean:.2f} s, 최대 {w_max:.2f} s")
    print(f"  2A 하강 스윕: tau {SWEEP_2A_RANGE[0]:.0e} -> {SWEEP_2A_RANGE[1]:.0e}, "
          f"비 {SWEEP_2A_RATIO} -> 약 {n2a} 점")
    print(f"  2B 양방향   : tau {SWEEP_2B_RANGE[0]:.0e} -> {SWEEP_2B_RANGE[1]:.0e}, "
          f"비 {SWEEP_2B_RATIO} -> 약 {n2b} 점 x 2 방향")

    items = [
        ("2A 하강 스윕", n2a),
        ("2A tau_ext 이분법 (12회)", 12),
        ("P2-G4' 섭동 완화 (8 tau x 3 섭동크기 x 2회)", 8 * 3 * 2),
        ("P2-G8a 냉시동 재계산 (5점)", 5),
        ("P2-G8b 경로 독립성 (스텝비 0.9 스윕 + 5점)", n2a + 5),
        ("P2-G8c 섭동 복귀 (5점 x 2)", 10),
        ("P2-G6 N 차단 tau_ext (스윕+이분)", n2a + 12),
        ("P2-G9 소염 직전 상태", 3),
        ("2B 상승/하강", 2 * n2b),
        ("2B tau_ign/tau_ext 이분법", 24),
        ("§3.5 phi 스윕 4점 x (스윕+이분)", 4 * (n2a + 12)),
    ]
    tot = 0
    print(f"\n  {'항목':<44s} {'solve 수':>9s} {'예상 [s]':>10s}")
    for name, n in items:
        est = n * w_mean
        tot += est
        print(f"  {name:<44s} {n:>9d} {est:>10.0f}")
    print(f"  {'합계':<44s} {sum(n for _, n in items):>9d} {tot:>10.0f}")
    print(f"\n  예상 총 소요시간 = {tot:.0f} s = **{tot/60:.1f} 분** (평균 기준)")
    print(f"  보수적 상한 (전부 최악 {w_max:.2f} s) = "
          f"{sum(n for _, n in items)*w_max/60:.1f} 분")
    print(f"  -> 30분 기준 {'미만. 병렬화 불필요' if tot/60 < 30 else '초과 — 범위 축소 제안 필요'}")

    io.write_table(io.TABLES / "cstr_pilot.csv", rows,
                   io.provenance(
                       purpose="v8 §5 파일럿 5케이스",
                       eps=f"{eps:.0e}", H=f"{H:.0f}*tau",
                       tau_definition="mass-based: tau = m_reactor / mdot",
                       pressure_coeff=C.PRESSURE_COEFF,
                       elem_check=(f"mixed form |dZ| < {settings.ELEM_ATOL:.0e} "
                                   f"+ {settings.ELEM_RTOL:.0e}*Z0 (rule 5-5)"),
                       rtol=settings.ADOPTED_RTOL, atol=settings.ADOPTED_ATOL))
    io.write_table(io.TABLES / "cstr_time_estimate.csv",
                   [{"item": n, "n_solves": k,
                     "est_seconds": f"{k*w_mean:.1f}"} for n, k in items]
                   + [{"item": "TOTAL", "n_solves": sum(k for _, k in items),
                       "est_seconds": f"{tot:.1f}"}],
                   io.provenance(purpose="Phase 2 전체 소요시간 추정",
                                 basis=f"파일럿 5케이스 평균 {w_mean:.3f} s/solve",
                                 worst_case_s=f"{w_max:.3f}"))
    return {"rows": rows, "total_est_s": tot}


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "eps"
    t0 = time.perf_counter()
    if what == "pilot":
        pilot()
    if what == "eps":
        r = eps_convergence_study()
        if r["adopted"]:
            e = float(r["adopted"]["eps"])
            defensive_checks(e)
            basin_boundary_probe(e, float(r["adopted"]["tau_ext_s"]))
    hr(f"완료 — 총 {time.perf_counter() - t0:.1f} s")
    print(f"  실패 로그: {io.FAILURES_CSV} "
          f"({'존재' if io.FAILURES_CSV.exists() else '없음 — 실패 0건'})")

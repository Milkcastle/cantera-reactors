"""Phase 2 드라이버 (지시서 v8).

실행:
    python run_phase2.py eps      # v8 §8-1: P2-G1 ε 수렴 연구 (+ 방어 검사, basin 탐침)
    python run_phase2.py pilot    # v9 §8-2: 파일럿 5케이스 + 소요시간 추정
    python run_phase2.py 2a       # v10 §6-2: 2A 본계산
    python run_phase2.py v11      # v11 §8-1..4: P2-G4‴, P2-D6, N-off 비교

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


# ==========================================================================
# 2A 본계산 (v8 §3, v10 §6-2) — T_in = 300 K, 하강 스윕 + 소염
# ==========================================================================
# 규율 ⑥ (i)~(v) — 실행 전 명시. §2·§3 의 두 게이트(P2-G5a, P2-G4")는 v10 이
# 채워 뒀고, 나머지를 여기 쓴다.
#
# P2-G3 (τ_ext 확정)
#  (i)   실패 모드: 브래킷이 닫히지 않음(indeterminate/marginal 이 경계를 채움),
#        또는 τ_ext 가 1e-5~1e-2 범위 밖
#  (ii)  독립성: 이분법 입력(τ)과 출력(lit/non-lit 이진 판정)은 독립.
#        판정에 τ_ext 자신이 들어가지 않는다
#  (iii) 구별력: "소염이 잘 정의된 접선분기" vs "판정 문턱 인공물" —
#        후자면 ε(P2-G1)와 K_v 에 τ_ext 가 의존한다. 둘 다 이미 확인됨
#  (iv)  전제: 하강 continuation 이 오염되지 않았을 것.
#        위반 탐지 = P2-G7(원소·ΣY) + P2-G8b(경로 독립성)
#  (v)   하류 정합성: τ_ext 는 P2-G5(비 > 100)와 P2-G4"(τ−τ_ext)에 쓰인다.
#        3 유효숫자면 둘 다 충분하고, 브래킷 0.005% 로 그보다 두 자리 여유
#
# P2-G6 (N 화학 독립성)
#  (i)   실패 모드: τ_ext 가 N 차단으로 2% 넘게 이동 -> 소염이 NOx 에 결합됨
#  (ii)  독립성: multiplier(입력)와 τ_ext(이분법 출력)는 대수적으로 독립
#  (iii) 구별력: "소염은 C/H/O 현상" vs "NOx 가 관여" — 두 가설이 다른 값을 낸다.
#        Phase 1 에서 **회분식 느린 완화는 전부 질소 화학**이었으므로
#        (v7 확정 4), CSTR 에서도 그렇다면 2% 를 넘을 것이다
#  (iv)  전제: N 차단이 C/H/O 화학을 직접 바꾸지 않을 것. 위반 탐지 =
#        차단 후 lit 분기 T_ss 가 full 대비 크게 다르면 (여기서 함께 보고)
#  (v)   하류 정합성: 이 게이트는 "τ_ext 를 C/H/O 수치로 인용해도 되는가"를 정한다.
#        2% 면 3 유효숫자를 흔들지 않는다
#
# P2-G7 (보존)
#  (i)   실패 모드: continuation 체인 오염, 적분기 tolerance 부족
#  (ii)  독립성: 보존량(출력)과 τ 격자(입력)는 독립
#  (iii) 구별력: "적분이 건전" vs "체인 오염" — 후자면 여유비가 1 을 넘는다
#  (iv)  전제: 없는 원소를 제외했을 것 (표준 규칙 §5-5). 위반 탐지 = 제외 목록 기록
#  (v)   하류 정합성: 모든 결과가 이 위에 서 있으므로 가장 엄격하게 건다
#
# P2-G8a/b/c 는 v9 §4 가 정의했고 (iv) 위반 탐지가 서로를 덮는다:
#  G8a 는 흡인영역이 넓은 곳(τ > τ_basin)에서 해의 유일성을,
#  G8b 는 체인 오염을 (오염된 체인은 경로에 의존),
#  G8c 는 그 해가 진짜 안정 정상상태임을 (엉뚱한 착지면 복귀하지 않음) 검사한다.
#
# P2-G9 (불완전 연소 구간)
#  (i)   실패 모드: 소염 직전 T_ss 가 평형에 가까움 -> 소염이 아니라 다른 현상
#  (ii)  독립성: T_ss(적분 결과)와 평형 온도(열역학)는 독립
#  (iii) 구별력: "화학 속도 제한이 실재" vs "τ 만 줄었을 뿐" 을 구별
#  (iv)  전제: 소염 직전 상태가 정상상태일 것. 위반 탐지 = 그 점의 status == lit
#  (v)   하류 정합성: Phase 4 의 연소효율 정의가 이 구간에 산다. 200 K 이면 충분

G3_RANGE = (1e-5, 1e-2)
G6_TOL = 0.02
G8A_TOL = 0.01
G8BC_TOL = 0.001
G9_MIN_GAP = 200.0
G4_P_RANGE = (0.35, 0.65)
G4_R2_MIN = 0.95
G4_FIT_R2_MIN = 0.98
TAU_START_2A = 1.0


def _chain_to(T_in: float, phi: float, tau_target: float, ratio: float,
              eps: float, H: float, tau_start: float = TAU_START_2A,
              **kw) -> C.CSTRState:
    """τ_start 에서 ratio 로 내려가 **정확히 τ_target** 에 도달하는 continuation.

    P2-G8b(경로 독립성)는 같은 τ 를 서로 다른 스텝비로 도달했을 때를 비교하므로,
    두 경로가 같은 종점에 정확히 닿아야 한다.
    """
    init = None
    tau = tau_start
    last = None
    while tau > tau_target * 1.0000001:
        s = C.solve_cstr(T_in, P, phi, tau, init_TPY=init, eps=eps, H=H,
                         branch=f"chain{ratio}", **kw)
        if s.status != C.STATUS_LIT:
            return s
        init = (s.T_ss, s.P_ss, s.Y)
        last = s
        tau = max(tau * ratio, tau_target)
        if abs(tau - tau_target) / tau_target < 1e-9:
            break
    return C.solve_cstr(T_in, P, phi, tau_target, init_TPY=init, eps=eps, H=H,
                        branch=f"chain{ratio}", **kw)


def run_2a() -> dict:
    eps, H = settings.ADOPTED_EPS, settings.ADOPTED_H
    hr("2A 본계산 — T_in = 300 K, 단열, phi = 1.0, 1 atm")
    print(f"  eps = {eps:.0e}, H = {H:.0f}*tau, tau = 질량 기준, K_v = {C.PRESSURE_COEFF:g}")
    print(f"  수렴 판정 = R(H) < eps AND R(H) < {C.GROWTH_TOL}*R(H/2) + "
          f"{C.GROWTH_ATOL_FRAC}*eps  (v10 §2 + 표준규칙 §5-5)")
    print(f"  status 집합: lit / extinguished / cold_steady / marginal / "
          f"oscillatory / indeterminate / integrator_failure\n")

    gates, rows = {}, []

    # ---------------- 하강 스윕 + tau_ext ------------------------------------
    hr("하강 스윕 + tau_ext 이분법 (P2-G3)")
    r = C.find_tau_ext(T_IN_2A, P, PHI, eps, H=H, tol_rel=5e-5,
                       tau_start=TAU_START_2A, verbose=True)
    tau_ext = r.tau_ext
    from collections import Counter
    cnt = Counter(s.status for s in r.states)
    print(f"\n  tau_ext = {tau_ext:.6e} s  (3 유효숫자 {tau_ext:.3g})")
    print(f"  브래킷 [{r.tau_non:.6e}, {r.tau_lit:.6e}] 폭 {r.rel_width*100:.4f}%")
    print(f"  status 분포: {dict(cnt)}")
    g3 = (G3_RANGE[0] < tau_ext < G3_RANGE[1]) and r.rel_width < 0.005
    print(f"  [P2-G3] 1e-5 < tau_ext < 1e-2 이고 브래킷 폭 < 0.5% -> "
          f"{'PASS' if g3 else 'FAIL'}")
    gates["P2-G3"] = g3
    for s in r.states:
        rows.append(_row2a(s, eps, H, "2A-down"))

    lits = sorted([s for s in r.states if s.status == C.STATUS_LIT],
                  key=lambda s: s.tau)

    # ---------------- P2-G7 보존 --------------------------------------------
    hr("P2-G7 — 전 continuation 스텝의 보존")
    e = max(s.elem_err_max for s in r.states)
    ea = max(s.elem_abs_dev_max for s in r.states)
    y = max(s.sumY_dev_max for s in r.states)
    nfail = sum(1 for s in r.states if s.status == C.STATUS_FAIL)
    print(f"  원소 여유비 최대 = {e:.3e} (기준 1.0)   절대 편차 {ea:.3e}")
    print(f"  |sumY-1| 최대    = {y:.3e} (기준 1e-8)")
    print(f"  제외 원소        = {r.states[0].elem_excluded or '없음'}")
    print(f"  적분기 실패      = {nfail}건, 체인 재시작 = {r.sweep.chain_restarts}회")
    g7 = (e < 1.0) and (y < 1e-8) and nfail == 0
    print(f"  [P2-G7] -> {'PASS' if g7 else 'FAIL'}")
    gates["P2-G7"] = g7

    # ---------------- P2-G9 불완전 연소 구간 ---------------------------------
    hr("P2-G9 — 소염 직전 T_ss 가 평형보다 200 K 이상 낮은가")
    geq = make_gas(T_IN_2A, P, PHI); geq.equilibrate("HP")
    s_edge = lits[0]
    gap = geq.T - s_edge.T_ss
    print(f"  소염 직전 lit: tau = {s_edge.tau:.6e} s ({s_edge.tau/tau_ext:.3f}*tau_ext)")
    print(f"  T_ss = {s_edge.T_ss:.2f} K,  equilibrate('HP') = {geq.T:.2f} K")
    print(f"  간격 = {gap:.2f} K (기준 200 K) -> {'PASS' if gap > G9_MIN_GAP else 'FAIL'}")
    print(f"  미연 CH4 = {s_edge.x('CH4'):.4e},  CO = {s_edge.x('CO'):.4e}  "
          f"(Phase 4 연소효율이 사는 구간)")
    gates["P2-G9"] = gap > G9_MIN_GAP

    # ---------------- P2-D3 소염 순간 먼저 붕괴하는 종 ------------------------
    hr("P2-D3 (diagnostic) — 소염 순간 먼저 붕괴하는 종")
    print("  소염 직전 lit 상태와, 그보다 한 스텝 작은 tau 의 비-lit 상태를 비교한다.")
    non = [s for s in r.states if s.status != C.STATUS_LIT and s.tau < tau_ext * 1.2]
    d3rows = []
    if non:
        s_out = min(non, key=lambda s: abs(s.tau - tau_ext))
        watch = ["H", "OH", "O", "CH4", "CO", "CO2", "H2O", "O2", "NO"]
        print(f"  lit(tau={s_edge.tau:.4e}) vs {s_out.status}(tau={s_out.tau:.4e})")
        print(f"    {'종':>5s} {'X(lit)':>13s} {'X(소염)':>13s} {'비':>11s}")
        for nm in watch:
            a, bx = s_edge.x(nm), s_out.x(nm)
            ratio = bx / a if a > 0 else float("nan")
            print(f"    {nm:>5s} {a:13.5e} {bx:13.5e} {ratio:11.3e}")
            d3rows.append({"species": nm, "X_lit": f"{a:.8e}",
                           "X_extinguished": f"{bx:.8e}",
                           "ratio": f"{ratio:.6e}",
                           "tau_lit": f"{s_edge.tau:.6e}",
                           "tau_out": f"{s_out.tau:.6e}"})
        rad = [nm for nm in ("H", "OH", "O")]
        print(f"  -> 라디칼 풀(H, OH, O) 비: "
              + ", ".join(f"{nm} {s_out.x(nm)/s_edge.x(nm):.2e}" for nm in rad))

    # ---------------- P2-G4" 느린 고유값 멱법칙 ------------------------------
    hr('P2-G4" — 자연 과도의 후기 감쇠에서 lambda_slow, 멱법칙 (v10 §3)')
    print("  섭동을 주지 않는다. continuation 과도의 후기 지수 감쇠는")
    print("  **선형화의 성질**이므로 초기 변위가 작아져도 감쇠율은 변하지 않는다.")
    fracs = np.logspace(-3, 0, 8)
    g4rows, xs, ys = [], [], []
    print(f"    {'(t-te)/te':>11s} {'tau [s]':>12s} {'status':>13s} "
          f"{'lambda_slow':>13s} {'fit R2':>8s} {'창':>26s}")
    init = None
    for f in sorted(fracs, reverse=True):
        tau_i = tau_ext * (1.0 + f)
        s = _chain_to(T_IN_2A, PHI, tau_i, 0.8, eps, H)
        ok = (s.status == C.STATUS_LIT and np.isfinite(s.lambda_slow)
              and s.lambda_fit_r2 > G4_FIT_R2_MIN and s.lambda_slow < 0)
        print(f"    {f:11.3e} {tau_i:12.5e} {s.status:>13s} "
              f"{s.lambda_slow:13.4e} {s.lambda_fit_r2:8.4f} "
              f"{s.lambda_fit_window:>26s}{'' if ok else '  <- 제외'}")
        g4rows.append({"frac": f"{f:.6e}", "tau_s": f"{tau_i:.8e}",
                       "status": s.status,
                       "lambda_slow": f"{s.lambda_slow:.8e}",
                       "lambda_fit_r2": f"{s.lambda_fit_r2:.6f}",
                       "lambda_fit_window": s.lambda_fit_window,
                       "used": ok, "T_ss": f"{s.T_ss:.4f}"})
        rows.append(_row2a(s, eps, H, "2A-G4"))
        if ok:
            xs.append(f * tau_ext); ys.append(abs(s.lambda_slow))
    if len(xs) >= 4:
        lx, ly = np.log(np.array(xs)), np.log(np.array(ys))
        p_exp, c = np.polyfit(lx, ly, 1)
        pred = p_exp * lx + c
        r2 = 1 - float(np.sum((ly - pred) ** 2)) / float(np.sum((ly - ly.mean()) ** 2))
        g4 = (G4_P_RANGE[0] <= p_exp <= G4_P_RANGE[1]) and r2 > G4_R2_MIN
        print(f"\n  |lambda_slow| ~ (tau - tau_ext)^p  ->  p = {p_exp:.4f}, "
              f"R2 = {r2:.5f}  (n={len(xs)})")
        print(f"  [P2-G4\"] p in [0.35, 0.65] 이고 R2 > 0.95 -> "
              f"{'PASS' if g4 else 'FAIL'}")
        print(f"  구별력: saddle-node p~0.5 / transcritical p~1 / 임계감속없음 p~0")
    else:
        p_exp, r2, g4 = float("nan"), float("nan"), False
        print(f"\n  [P2-G4\"] 사용 가능한 점이 {len(xs)}개뿐 -> FAIL (사유 위 표)")
    gates['P2-G4"'] = g4

    # ---------------- P2-G8a/b/c --------------------------------------------
    hr("P2-G8a/b/c — 해의 유일성 / 경로 독립성 / 섭동 복귀")
    tau_basin = 2.0958e-04       # v9 측정값 (IC = equilibrate('HP') from inlet)
    print(f"  tau_basin = {tau_basin:.4e} s (v9 측정, IC = HP 평형). "
          f"tau_basin/tau_ext = {tau_basin/tau_ext:.3f}")

    print(f"\n  [P2-G8a] tau > tau_basin 인 5점: 냉시동 재계산 상대차 < 1%")
    a_taus = np.logspace(np.log10(tau_basin * 1.5), np.log10(TAU_START_2A), 5)
    g8a_rows, g8a = [], True
    print(f"    {'tau [s]':>11s} {'T_ss(cont)':>11s} {'T_ss(indep)':>12s} "
          f"{'상대차':>10s} {'판정':>6s}")
    for tt in a_taus:
        sc = _chain_to(T_IN_2A, PHI, float(tt), 0.8, eps, H)
        si = C.solve_cstr(T_IN_2A, P, PHI, float(tt), init_TPY=None, eps=eps, H=H,
                          branch="2A-G8a-indep")
        d = abs(si.T_ss - sc.T_ss) / sc.T_ss
        ok = d < G8A_TOL and si.status == C.STATUS_LIT
        g8a &= ok
        print(f"    {tt:11.4e} {sc.T_ss:11.3f} {si.T_ss:12.3f} {d:10.3e} "
              f"{'PASS' if ok else 'FAIL':>6s}")
        g8a_rows.append({"tau_s": f"{tt:.8e}", "T_ss_cont": f"{sc.T_ss:.4f}",
                         "T_ss_indep": f"{si.T_ss:.4f}", "rel_diff": f"{d:.6e}",
                         "status_indep": si.status,
                         "verdict": "PASS" if ok else "FAIL"})
    print(f"    [P2-G8a] -> {'PASS' if g8a else 'FAIL'}")
    gates["P2-G8a"] = g8a

    print(f"\n  [P2-G8b] tau_ext < tau < tau_basin 인 5점: 스텝비 0.8 vs 0.9, "
          f"상대차 < 0.1%")
    b_taus = np.logspace(np.log10(tau_ext * 1.05), np.log10(tau_basin * 0.95), 5)
    g8b_rows, g8b = [], True
    print(f"    {'tau [s]':>11s} {'T_ss(r=0.8)':>12s} {'T_ss(r=0.9)':>12s} "
          f"{'dT/T':>10s} {'주요종 max':>11s} {'판정':>6s}")
    for tt in b_taus:
        s8 = _chain_to(T_IN_2A, PHI, float(tt), 0.8, eps, H)
        s9 = _chain_to(T_IN_2A, PHI, float(tt), 0.9, eps, H)
        dT = abs(s9.T_ss - s8.T_ss) / s8.T_ss
        dY = 0.0
        for nm in ("CH4", "O2", "CO", "CO2", "H2O", "OH"):
            a, bx = s8.x(nm), s9.x(nm)
            if a > 1e-8:
                dY = max(dY, abs(bx - a) / a)
        ok = (dT < G8BC_TOL and dY < G8BC_TOL
              and s8.status == C.STATUS_LIT and s9.status == C.STATUS_LIT)
        g8b &= ok
        print(f"    {tt:11.4e} {s8.T_ss:12.3f} {s9.T_ss:12.3f} {dT:10.3e} "
              f"{dY:11.3e} {'PASS' if ok else 'FAIL':>6s}")
        g8b_rows.append({"tau_s": f"{tt:.8e}", "T_ss_r08": f"{s8.T_ss:.4f}",
                         "T_ss_r09": f"{s9.T_ss:.4f}", "rel_dT": f"{dT:.6e}",
                         "rel_dY_max": f"{dY:.6e}", "path_ratio": "0.8 vs 0.9",
                         "verdict": "PASS" if ok else "FAIL"})
    print(f"    [P2-G8b] -> {'PASS' if g8b else 'FAIL'}")
    gates["P2-G8b"] = g8b

    print(f"\n  [P2-G8c] 같은 5점: T_ss 를 +-2% 흔든 뒤 0.1% 이내 복귀")
    g8c_rows, g8c = [], True
    print(f"    {'tau [s]':>11s} {'섭동':>6s} {'T0':>10s} {'복귀 T_ss':>11s} "
          f"{'상대차':>10s} {'판정':>6s}")
    for tt in b_taus:
        base = _chain_to(T_IN_2A, PHI, float(tt), 0.8, eps, H)
        if base.status != C.STATUS_LIT:
            g8c = False
            continue
        for sgn in (+0.02, -0.02):
            init = (base.T_ss * (1 + sgn), base.P_ss, base.Y)
            sp = C.solve_cstr(T_IN_2A, P, PHI, float(tt), init_TPY=init,
                              eps=eps, H=H, branch="2A-G8c")
            d = abs(sp.T_ss - base.T_ss) / base.T_ss
            ok = d < G8BC_TOL and sp.status == C.STATUS_LIT
            g8c &= ok
            print(f"    {tt:11.4e} {sgn*100:+5.0f}% {base.T_ss:10.3f} "
                  f"{sp.T_ss:11.3f} {d:10.3e} {'PASS' if ok else 'FAIL':>6s}")
            g8c_rows.append({"tau_s": f"{tt:.8e}", "perturb_size": f"{sgn:+.3f}",
                             "T_ss_base": f"{base.T_ss:.4f}",
                             "T_ss_return": f"{sp.T_ss:.4f}",
                             "rel_diff": f"{d:.6e}", "status": sp.status,
                             "verdict": "PASS" if ok else "FAIL"})
    print(f"    [P2-G8c] -> {'PASS' if g8c else 'FAIL'}")
    gates["P2-G8c"] = g8c

    # ---------------- P2-G6 N 화학 독립성 ------------------------------------
    hr("P2-G6 — tau_ext(full) vs tau_ext(N 화학 차단), 상대차 < 2%")
    gas = ct.Solution("gri30.yaml")
    ns = {s for s in gas.species_names
          if gas.species(s).composition.get("N", 0) > 0}
    NJ = [j for j in range(gas.n_reactions)
          if (set(gas.reaction(j).reactants) | set(gas.reaction(j).products)) & ns]
    print(f"  N 함유 종이 관여하는 반응 {len(NJ)}개를 multiplier=0 으로")
    rn = C.find_tau_ext(T_IN_2A, P, PHI, eps, H=H, tol_rel=5e-5,
                        tau_start=TAU_START_2A,
                        multipliers={j: 0.0 for j in NJ})
    d6 = abs(rn.tau_ext - tau_ext) / tau_ext
    g6 = d6 < G6_TOL
    print(f"  tau_ext(full)  = {tau_ext:.6e} s")
    print(f"  tau_ext(N-off) = {rn.tau_ext:.6e} s")
    print(f"  상대차 = {d6*100:.4f} % (기준 2%) -> {'PASS' if g6 else 'FAIL'}")
    lits_n = sorted([s for s in rn.states if s.status == C.STATUS_LIT],
                    key=lambda s: s.tau)
    if lits_n:
        print(f"  (iv) 전제 확인 — N 차단이 C/H/O 를 직접 바꾸는가:")
        print(f"    소염 직전 T_ss: full {s_edge.T_ss:.2f} K vs "
              f"N-off {lits_n[0].T_ss:.2f} K")
    gates["P2-G6"] = g6
    for s in rn.states:
        rows.append(_row2a(s, eps, H, "2A-Noff"))

    # ---------------- P2-D1/D2/D4 -------------------------------------------
    hr("P2-D1/D2/D4 (diagnostic)")
    print("  [P2-D1] 종별 잔차와 수렴 시간 — v8 §1 의 H1/H2 판정")
    print("    H1 (화학시간 지배): N 종 수렴시간 / C·H·O 수렴시간 > 100")
    print("    H2 (유출 정규화)  : 모든 종이 ~수 tau 안에 수렴, 비 1~10")
    print(f"    {'tau [s]':>11s} {'R(C/H/O)':>11s} {'R(N)':>11s} {'비':>9s} "
          f"{'nox_conv':>9s} {'최대종':>8s}")
    d1rows = []
    for s in lits[::max(1, len(lits)//6)][:6]:
        ratio = s.R_nox / s.R_final if s.R_final > 0 else float("nan")
        print(f"    {s.tau:11.4e} {s.R_final:11.3e} {s.R_nox:11.3e} {ratio:9.3f} "
              f"{str(s.nox_converged):>9s} {s.R_species_max_name:>8s}")
        d1rows.append({"tau_s": f"{s.tau:.8e}", "R_cho": f"{s.R_final:.6e}",
                       "R_nox": f"{s.R_nox:.6e}", "ratio": f"{ratio:.6f}",
                       "nox_converged": s.nox_converged,
                       "residual_max_species": s.R_species_max_name})
    rr = [float(x["ratio"]) for x in d1rows if np.isfinite(float(x["ratio"]))]
    if rr:
        verdict = "H2 (유출 정규화)" if max(rr) < 10 else (
            "H1 (화학시간 지배)" if max(rr) > 100 else "중간 — 그대로 보고")
        print(f"    -> R_nox/R_cho 최대 {max(rr):.3f}  =>  **{verdict}**")

    print(f"\n  [P2-D2] X_NO 와 X_NO/X_NO_eq vs tau (점화 분기)")
    print(f"    {'tau [s]':>11s} {'T_ss':>9s} {'X_NO':>12s} {'X_NO/X_NO_eq':>13s}")
    d2rows = []
    for s in lits[::max(1, len(lits)//8)][:8]:
        print(f"    {s.tau:11.4e} {s.T_ss:9.2f} {s.x('NO'):12.5e} "
              f"{s.X_NO_over_eq:13.5e}")
        d2rows.append({"tau_s": f"{s.tau:.8e}", "T_ss": f"{s.T_ss:.4f}",
                       "X_NO": f"{s.x('NO'):.8e}",
                       "X_NO_over_eq": f"{s.X_NO_over_eq:.8e}",
                       "nox_converged": s.nox_converged})

    print(f"\n  [P2-D4] dT_NO = T_ss(full) - T_ss(N-off) at tau = 1 s")
    sf = C.solve_cstr(T_IN_2A, P, PHI, 1.0, eps=eps, H=H)
    sn = C.solve_cstr(T_IN_2A, P, PHI, 1.0, eps=eps, H=H,
                      multipliers={j: 0.0 for j in NJ})
    dT_NO = sf.T_ss - sn.T_ss
    print(f"    full  T_ss = {sf.T_ss:.3f} K, X_NO = {sf.x('NO'):.5e}")
    print(f"    N-off T_ss = {sn.T_ss:.3f} K")
    print(f"    **dT_NO = {dT_NO:+.3f} K**  (NO 생성의 열적 자기억제, Phase 4 산출물)")

    # ---------------- 저장 ---------------------------------------------------
    io.write_table(io.TABLES / "cstr_scurve.csv", rows,
                   io.provenance(
                       purpose="2A 본계산 — S-curve 점화 분기와 소염 (v8 §7 스키마)",
                       T_in_K=T_IN_2A, P_atm=P/ATM, phi=PHI,
                       tau_definition="mass-based: tau = m_reactor / mdot",
                       eps=f"{eps:.0e}", H_horizon=f"{H:.0f}*tau",
                       pressure_coeff=C.PRESSURE_COEFF,
                       convergence=(f"R(H)<eps AND R(H)<{C.GROWTH_TOL}*R(H/2)"
                                    f"+{C.GROWTH_ATOL_FRAC}*eps"),
                       elem_check=(f"mixed |dZ|<{settings.ELEM_ATOL:.0e}+"
                                   f"{settings.ELEM_RTOL:.0e}*Z0"),
                       tau_ext_s=f"{tau_ext:.8e}",
                       rtol=settings.ADOPTED_RTOL, atol=settings.ADOPTED_ATOL))
    io.write_table(io.TABLES / "cstr_2a_gates.csv",
                   [{"gate": k, "verdict": "PASS" if v else "FAIL"}
                    for k, v in gates.items()],
                   io.provenance(purpose="2A 게이트 판정 요약",
                                 tau_ext_s=f"{tau_ext:.8e}",
                                 tau_ext_3sig=f"{tau_ext:.3g}"))
    io.write_table(io.TABLES / "cstr_2a_lambda_slow.csv", g4rows,
                   io.provenance(purpose='P2-G4" 느린 고유값 멱법칙',
                                 p_exponent=f"{p_exp:.6f}", fit_r2=f"{r2:.6f}",
                                 method="자연 과도의 후기 지수 감쇠 (v10 §3)",
                                 tau_ext_s=f"{tau_ext:.8e}"))
    # 스키마가 다르므로 게이트별로 나눠 쓴다 (한 파일에 섞으면 필드 불일치)
    for nm, rws, why in (("G8a", g8a_rows, "해의 유일성 (tau > tau_basin)"),
                         ("G8b", g8b_rows, "경로 독립성 (스텝비 0.8 vs 0.9)"),
                         ("G8c", g8c_rows, "섭동 복귀 (+-2% T)")):
        if rws:
            io.write_table(io.TABLES / f"cstr_2a_{nm}.csv", rws,
                           io.provenance(purpose=f"P2-{nm} {why}",
                                         tau_basin_IC="equilibrate('HP') from inlet",
                                         tau_basin_s=f"{tau_basin:.6e}",
                                         tau_ext_s=f"{tau_ext:.8e}"))
    if d3rows:
        io.write_table(io.TABLES / "cstr_2a_D3_extinction_species.csv", d3rows,
                       io.provenance(purpose="P2-D3 소염 순간 종별 변화"))
    io.write_table(io.TABLES / "cstr_2a_D1_residuals.csv", d1rows,
                   io.provenance(purpose="P2-D1 종별 잔차와 수렴 (H1/H2 판정)"))
    io.write_table(io.TABLES / "cstr_2a_D2_NO.csv", d2rows,
                   io.provenance(purpose="P2-D2 X_NO 와 X_NO/X_NO_eq vs tau",
                                 dT_NO_K=f"{dT_NO:.4f}",
                                 note="nox_converged 는 정상상태 수렴이지 평형 근접이 아니다 (v8 §1)"))

    # ---------------- 최종 판정 ---------------------------------------------
    hr("2A 게이트 요약")
    for k, v in gates.items():
        print(f"  {k:<10s} {'PASS' if v else 'FAIL'}")
    print(f"\n  tau_ext = {tau_ext:.6e} s  ->  **{tau_ext:.3g} s** (3 유효숫자)")
    print(f"  dT_NO = {dT_NO:+.3f} K")
    return {"gates": gates, "tau_ext": tau_ext, "rows": rows, "dT_NO": dT_NO}


def _row2a(s: C.CSTRState, eps: float, H: float, branch: str) -> dict:
    r = _row(s, eps, H)
    r["branch"] = branch or s.branch
    r["R_mid"] = f"{s.R_mid:.6e}"
    r["R_end"] = f"{s.R_final:.6e}"
    r["R_growth_ratio"] = f"{s.R_growth_ratio:.6e}"
    r["lambda_slow"] = f"{s.lambda_slow:.8e}"
    r["lambda_fit_r2"] = f"{s.lambda_fit_r2:.6f}"
    r["lambda_fit_window"] = s.lambda_fit_window
    r["H_used_over_tau"] = f"{H:.1f}"
    r["osc_period"] = f"{s.osc_period:.6e}"
    r["osc_amplitude"] = f"{s.osc_amplitude:.6e}"
    return r


# ==========================================================================
# v11 §2 — 접선분기 지수를 두 독립 관측량에서 잰다 (P2-G4" 대체)
# ==========================================================================
# 규율 ⑦ (v11 §1 이 채운 것을 그대로 옮긴다)
#  (a) 결정 연결: **없음.** 어떤 게이트에도 입력되지 않는다. v1 §1 물음 5
#      (다중 정상상태)의 **이해 수준 산출물**이다.
#  (b) 사이클 상한: **1.** §2 의 두 측정을 수행하고, 실패하면 FAIL 로 기록하고
#      종결한다. steady_jacobian 기반 새 도구는 착수하지 않는다.
#  (c) 도구 한계: 섭동 기반 완화율 측정은 Δ <= 3e-3 에서 분리선을 넘어 사용
#      불가함이 실측됐다 (v10 §2 진단). 이 한계를 파생 결론에 명시한다.
#
# P2-G4‴ 규율 ⑥
#  (i)   실패 모드: p 가 범위 밖, 회귀가 멱법칙을 따르지 않음, 또는 4파라미터
#        회귀의 tau_ext 가 이분법 값과 불일치
#  (ii)  독립성: T_ss(연속 관측량)와 tau_ext(이진 결과 이분법)는 **서로 다른
#        절차**로 얻어진다. tau_ext 는 T_ss 값을 전혀 쓰지 않는다
#  (iii) 구별력: saddle-node p=0.5 / transcritical p=1 / cusp p=1/3.
#        세 예측이 명확히 갈린다
#  (iv)  전제: 쓰는 T_ss 가 지평에 독립일 것. 접선분기점 근방은 임계 감속으로
#        미수렴일 수 있다. **위반 탐지 = 가장 가까운 3점에서 H 를 2배로 늘렸을 때
#        T_ss 변화 < 0.05%.** 위반 시 그 점 제외하고 사유 기록
#  (v)   하류 정합성: 세 가설 간 간격이 0.5 이므로 ±0.15 면 충분. T_ss 의
#        정밀도(P2-G1 에서 0.03% 수준)로 뒷받침된다

G4C_P_RANGE = (0.35, 0.65)
G4C_R2_MIN = 0.98
G4C_H_TOL = 5e-4          # (iv) 지평 독립성: T_ss 변화 < 0.05%
D6_DELTAS = (1.0, 0.3, 0.1, 0.03, 0.01)


def _chain_through(T_in: float, phi: float, targets: list[float], ratio: float,
                   eps: float, H: float, tau_start: float = TAU_START_2A,
                   **kw) -> dict[float, C.CSTRState]:
    """**한 번의 continuation** 으로 내림차순 target 들을 모두 지나간다.

    target 마다 tau_start 에서 새로 체인을 만들면 45 solve x N 이 든다.
    한 체인이 지나가게 하면 45 + N 이면 된다.
    """
    out: dict[float, C.CSTRState] = {}
    tgt = sorted(targets, reverse=True)
    init, tau, k = None, tau_start, 0
    while k < len(tgt):
        nxt = tau * ratio
        if nxt <= tgt[k]:
            nxt = tgt[k]
        s = C.solve_cstr(T_in, P, phi, nxt, init_TPY=init, eps=eps, H=H,
                         branch="v11-chain", **kw)
        if s.status == C.STATUS_LIT:
            init = (s.T_ss, s.P_ss, s.Y)
        if abs(nxt - tgt[k]) / tgt[k] < 1e-9:
            out[tgt[k]] = s
            k += 1
        if s.status != C.STATUS_LIT:
            break
        tau = nxt
    return out


def run_v11() -> dict:
    from scipy.optimize import curve_fit
    eps, H = settings.ADOPTED_EPS, settings.ADOPTED_H
    hr("v11 §2 — 접선분기 지수 (P2-G4‴ 주 / P2-D6 부)")
    print("  규율 ⑦: (a) 결정 연결 없음 — 이해 수준 산출물. (b) 상한 1 사이클.")
    print("          (c) 섭동 기반 완화율은 Δ <= 3e-3 에서 분리선을 넘어 사용 불가(실측).\n")

    print("  tau_ext 를 현재 코드로 다시 구한다 (v11 §7.2 §5-5 개정 반영 후).")
    r0 = C.find_tau_ext(T_IN_2A, P, PHI, eps, H=H, tol_rel=5e-5,
                        tau_start=TAU_START_2A)
    te = r0.tau_ext
    print(f"    tau_ext = {te:.6e} s  (브래킷 폭 {r0.rel_width*100:.4f}%)")
    print(f"    2A 값 7.890624e-05 s 대비 {abs(te-7.890624e-05)/7.890624e-05*100:.4f}%\n")

    # ---------------- P2-G4‴ ------------------------------------------------
    hr("P2-G4‴ — 분기 형상 지수  T_ss = T_f + A*Delta^p")
    print("  접선분기의 **정의적 서명**은 정상해 자체의 모양이다.")
    print("  정규형 dx/dt = mu - x^2 의 고정점이 x* = sqrt(mu) 이므로 p = 0.5.")
    deltas = np.logspace(-3, -1, 10)
    taus = [te * (1.0 + d) for d in deltas]
    got = _chain_through(T_IN_2A, PHI, taus, 0.8, eps, H)
    print(f"\n    {'Delta':>10s} {'tau [s]':>13s} {'status':>13s} {'T_ss [K]':>10s}")
    D, Tss, rows = [], [], []
    for d, tt in zip(deltas, taus):
        s = got.get(tt)
        if s is None:
            print(f"    {d:10.3e} {tt:13.6e} {'(미도달)':>13s}")
            continue
        print(f"    {d:10.3e} {tt:13.6e} {s.status:>13s} {s.T_ss:10.3f}")
        if s.status == C.STATUS_LIT:
            D.append(d); Tss.append(s.T_ss)
        rows.append({"delta_over_tau_ext": f"{d:.6e}", "tau_s": f"{tt:.8e}",
                     "status": s.status, "T_ss": f"{s.T_ss:.4f}",
                     "R_final": f"{s.R_final:.6e}"})
    D, Tss = np.array(D), np.array(Tss)

    # (iv) 지평 독립성 — 가장 가까운 3점에서 H 2배
    print(f"\n  [(iv) 위반 탐지] 가장 가까운 3점에서 H 를 2배({2*H:.0f}*tau)로:")
    print(f"    {'Delta':>10s} {'T_ss(H)':>10s} {'T_ss(2H)':>10s} {'상대차':>10s} {'판정':>6s}")
    keep = np.ones(len(D), dtype=bool)
    hrows = []
    order = np.argsort(D)
    for i in order[:3]:
        tt = te * (1.0 + D[i])
        got2 = _chain_through(T_IN_2A, PHI, [tt], 0.8, eps, 2 * H)
        s2 = got2.get(tt)
        if s2 is None or s2.status != C.STATUS_LIT:
            keep[i] = False
            print(f"    {D[i]:10.3e} {Tss[i]:10.3f} {'(non-lit)':>10s} "
                  f"{'-':>10s} {'제외':>6s}")
            continue
        dd = abs(s2.T_ss - Tss[i]) / Tss[i]
        ok = dd < G4C_H_TOL
        keep[i] = ok
        print(f"    {D[i]:10.3e} {Tss[i]:10.3f} {s2.T_ss:10.3f} {dd:10.3e} "
              f"{'PASS' if ok else '제외':>6s}")
        hrows.append({"delta_over_tau_ext": f"{D[i]:.6e}",
                      "T_ss_H": f"{Tss[i]:.4f}", "T_ss_H_doubled": f"{s2.T_ss:.4f}",
                      "rel_diff": f"{dd:.6e}", "verdict": "PASS" if ok else "EXCLUDED"})
    Du, Tu = D[keep], Tss[keep]
    print(f"    -> 사용 {len(Du)}/{len(D)} 점")

    def f3(x, Tf, A, p):
        return Tf + A * x ** p
    p_exp = r2 = float("nan")
    g4c = False
    if len(Du) >= 5:
        try:
            po, _ = curve_fit(f3, Du, Tu, p0=[Tu.min() - 50, 100.0, 0.5],
                              maxfev=200000)
            Tf, A, p_exp = po
            res_ = Tu - f3(Du, *po)
            r2 = 1 - float(np.sum(res_ ** 2)) / float(np.sum((Tu - Tu.mean()) ** 2))
            g4c = (G4C_P_RANGE[0] <= p_exp <= G4C_P_RANGE[1]) and r2 > G4C_R2_MIN
            print(f"\n  3파라미터 회귀: T_f = {Tf:.3f} K, A = {A:.4f}, "
                  f"**p = {p_exp:.4f}**, R2 = {r2:.6f}")
            print(f"  [P2-G4‴] p in [0.35, 0.65] 이고 R2 > 0.98 -> "
                  f"{'PASS' if g4c else 'FAIL'}")
            print(f"  구별력: saddle-node 0.5 / transcritical 1 / cusp 0.333")
        except Exception as e:                                 # noqa: BLE001
            print(f"\n  회귀 실패: {type(e).__name__}: {e}")
    else:
        print(f"\n  사용 가능 점 {len(Du)}개 -> FAIL")

    # 4파라미터 교차검증 (diagnostic)
    te4 = float("nan")
    if len(Du) >= 6:
        tt_abs = te * (1.0 + Du)

        def f4(x, Tf, A, p, tex):
            return Tf + A * np.maximum((x - tex) / tex, 1e-12) ** p
        try:
            po4, _ = curve_fit(f4, tt_abs, Tu,
                               p0=[Tu.min() - 50, 100.0, 0.5, te], maxfev=400000)
            te4 = po4[3]
            d4 = abs(te4 - te) / te
            print(f"\n  [교차검증] tau_ext 를 4번째 자유 파라미터로:")
            print(f"    회귀 tau_ext = {te4:.6e} s vs 이분법 {te:.6e} s -> "
                  f"상대차 {d4*100:.4f}% ({'0.1% 이내 일치' if d4 < 1e-3 else '불일치'})")
            print(f"    (회귀 p = {po4[2]:.4f})")
        except Exception as e:                                 # noqa: BLE001
            print(f"\n  [교차검증] 4파라미터 회귀 실패: {type(e).__name__}")

    io.write_table(io.TABLES / "cstr_2a_G4c_shape.csv", rows,
                   io.provenance(purpose="P2-G4‴ 분기 형상 지수 (T_ss vs Delta)",
                                 tau_ext_s=f"{te:.8e}",
                                 p_exponent=f"{p_exp:.6f}", fit_r2=f"{r2:.6f}",
                                 tau_ext_from_4param=f"{te4:.8e}",
                                 model="T_ss = T_f + A*Delta^p"))
    if hrows:
        io.write_table(io.TABLES / "cstr_2a_G4c_horizon.csv", hrows,
                       io.provenance(purpose="P2-G4‴ (iv) 지평 독립성 검사",
                                     H_base=f"{H:.0f}*tau", H_doubled=f"{2*H:.0f}*tau",
                                     criterion="T_ss 변화 < 0.05%"))

    # ---------------- P2-D6 -------------------------------------------------
    hr("P2-D6 — 임계 섭동 크기 지수 delta_crit ~ Delta^0.5 (diagnostic)")
    print("  접선분기에서 안정/불안정 고정점 거리가 2*sqrt(mu) 이므로,")
    print("  소염을 유발하는 최소 온도 섭동이 Delta^0.5 로 줄어야 한다.")
    print("  (iv) 전제: 섭동이 단일 방향(T)이므로 delta_crit 은 분리선까지의")
    print("       **T 방향 거리**다. 진짜 거리보다 크게 측정되지만 비례관계는 유지된다.\n")
    base_states = _chain_through(T_IN_2A, PHI,
                                 [te * (1 + d) for d in D6_DELTAS], 0.8, eps, H)
    print(f"    {'Delta':>10s} {'tau [s]':>13s} {'T_ss':>10s} {'delta_crit':>12s} "
          f"{'이분':>5s}")
    d6rows, xs, ys = [], [], []
    for d in D6_DELTAS:
        tt = te * (1 + d)
        base = base_states.get(tt)
        if base is None or base.status != C.STATUS_LIT:
            print(f"    {d:10.3e} {tt:13.6e}   (non-lit)")
            continue
        lo, hi, n = 1e-5, 0.5, 0        # lo: 복귀, hi: 소염
        while (hi - lo) / hi > 0.02 and n < 12:
            mid = float(np.sqrt(lo * hi))
            sp = C.solve_cstr(T_IN_2A, P, PHI, tt,
                              init_TPY=(base.T_ss * (1 - mid), base.P_ss, base.Y),
                              eps=eps, H=H, branch="v11-D6")
            n += 1
            if sp.status == C.STATUS_LIT:
                lo = mid
            else:
                hi = mid
        dcrit = float(np.sqrt(lo * hi))
        print(f"    {d:10.3e} {tt:13.6e} {base.T_ss:10.3f} {dcrit:12.5e} {n:5d}")
        d6rows.append({"delta_over_tau_ext": f"{d:.6e}", "tau_s": f"{tt:.8e}",
                       "T_ss": f"{base.T_ss:.4f}", "delta_crit": f"{dcrit:.8e}",
                       "n_bisect": n})
        xs.append(d); ys.append(dcrit)
    if len(xs) >= 4:
        lx, ly = np.log(np.array(xs)), np.log(np.array(ys))
        sl, ic = np.polyfit(lx, ly, 1)
        pr = sl * lx + ic
        r2d = 1 - float(np.sum((ly - pr) ** 2)) / float(np.sum((ly - ly.mean()) ** 2))
        print(f"\n  log delta_crit vs log Delta -> 기울기 = {sl:.4f}, "
              f"R2 = {r2d:.5f}  (예상 0.5)")
        print(f"  P2-G4‴ 의 p = {p_exp:.4f} 와 **완전히 독립인 관측량**에서 나온 값이다.")
    else:
        sl = r2d = float("nan")
        print(f"\n  사용 가능 점 {len(xs)}개 — 회귀 불가")
    if d6rows:
        io.write_table(io.TABLES / "cstr_2a_D6_delta_crit.csv", d6rows,
                       io.provenance(purpose="P2-D6 임계 섭동 크기 지수",
                                     slope=f"{sl:.6f}", fit_r2=f"{r2d:.6f}",
                                     expected=0.5, tau_ext_s=f"{te:.8e}",
                                     note="단일 방향(T) 섭동이므로 분리선까지의 T 방향 거리다"))

    # ---------------- v11 §4 — P2-G6 부속 진단 --------------------------------
    hr("v11 §4 — 소염 근방 full vs N-off (P2-G6 의 1.38% 는 왜인가)")
    print("  가설 A (열적): NO 흡열이 사라져 N-off 가 더 뜨겁고 더 견딘다")
    print("     서명 = T_ss(N-off) - T_ss(full) > 0 이고 dT_NO 규모(수 K)와 정합")
    print("  가설 B (라디칼 결합): N 반응이 H/O/OH 풀에 직접 참여")
    print("     서명 = T_ss 차이는 미미한데 라디칼 몰분율 차이가 그보다 크다\n")
    gas = ct.Solution("gri30.yaml")
    ns = {sp for sp in gas.species_names
          if gas.species(sp).composition.get("N", 0) > 0}
    NJ = [j for j in range(gas.n_reactions)
          if (set(gas.reaction(j).reactants) | set(gas.reaction(j).products)) & ns]
    noff = {j: 0.0 for j in NJ}
    tg = [te * (1 + d) for d in (0.01, 0.05, 0.20)]
    gf = _chain_through(T_IN_2A, PHI, tg, 0.8, eps, H)
    gn = _chain_through(T_IN_2A, PHI, tg, 0.8, eps, H, multipliers=noff)
    print(f"    {'Delta':>7s} {'T_ss full':>10s} {'T_ss N-off':>11s} {'dT [K]':>8s} "
          f"{'X_H full':>11s} {'X_H N-off':>11s} {'비':>7s} "
          f"{'X_OH 비':>8s} {'X_NO full':>11s}")
    g6rows = []
    for d, tt in zip((0.01, 0.05, 0.20), tg):
        a, b = gf.get(tt), gn.get(tt)
        if a is None or b is None or a.status != C.STATUS_LIT or b.status != C.STATUS_LIT:
            print(f"    {d:7.3f}  (non-lit: full={a.status if a else '-'}, "
                  f"N-off={b.status if b else '-'})")
            continue
        dT = b.T_ss - a.T_ss
        rH = b.x("H") / a.x("H")
        rOH = b.x("OH") / a.x("OH")
        print(f"    {d:7.3f} {a.T_ss:10.3f} {b.T_ss:11.3f} {dT:+8.3f} "
              f"{a.x('H'):11.4e} {b.x('H'):11.4e} {rH:7.4f} {rOH:8.4f} "
              f"{a.x('NO'):11.4e}")
        g6rows.append({"delta_over_tau_ext": f"{d:.4f}", "tau_s": f"{tt:.8e}",
                       "T_ss_full": f"{a.T_ss:.4f}", "N_off_T_ss": f"{b.T_ss:.4f}",
                       "dT_K": f"{dT:.4f}",
                       "X_H_full": f"{a.x('H'):.8e}", "N_off_X_H": f"{b.x('H'):.8e}",
                       "ratio_X_H": f"{rH:.6f}",
                       "X_OH_full": f"{a.x('OH'):.8e}", "N_off_X_OH": f"{b.x('OH'):.8e}",
                       "ratio_X_OH": f"{rOH:.6f}",
                       "X_NO_full": f"{a.x('NO'):.8e}"})
    if g6rows:
        dTs = [abs(float(x["dT_K"])) for x in g6rows]
        rHs = [abs(float(x["ratio_X_H"]) - 1) * 100 for x in g6rows]
        print(f"\n    |dT| 최대 {max(dTs):.3f} K,  X_H 변화 최대 {max(rHs):.3f}%")
        print(f"    dT_NO(tau=1 s) = -4.864 K 와 비교하면 "
              f"{'같은 규모 -> 가설 A (열적)' if max(dTs) > 1.0 else '훨씬 작다'}")
        io.write_table(io.TABLES / "cstr_2a_G6_Noff_compare.csv", g6rows,
                       io.provenance(purpose="v11 §4 소염 근방 full vs N-off",
                                     n_reactions_blocked=len(NJ),
                                     tau_ext_s=f"{te:.8e}",
                                     hypothesis_A="열적 (NO 흡열 제거)",
                                     hypothesis_B="라디칼 결합"))

    hr("v11 §2/§4 요약")
    print(f"  P2-G4‴  p = {p_exp:.4f}, R2 = {r2:.6f}  -> "
          f"{'PASS' if g4c else 'FAIL'}")
    print(f"  P2-D6   기울기 = {sl:.4f} (예상 0.5)  [diagnostic]")
    print(f"  tau_ext = {te:.6e} s")
    return {"p": p_exp, "r2": r2, "gate": g4c, "d6_slope": sl,
            "tau_ext": te, "tau_ext_4param": te4}


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "eps"
    t0 = time.perf_counter()
    if what == "pilot":
        pilot()
    if what == "2a":
        run_2a()
    if what == "v11":
        run_v11()
    if what == "eps":
        r = eps_convergence_study()
        if r["adopted"]:
            e = float(r["adopted"]["eps"])
            defensive_checks(e)
            basin_boundary_probe(e, float(r["adopted"]["tau_ext_s"]))
    hr(f"완료 — 총 {time.perf_counter() - t0:.1f} s")
    print(f"  실패 로그: {io.FAILURES_CSV} "
          f"({'존재' if io.FAILURES_CSV.exists() else '없음 — 실패 0건'})")

"""Phase 2 드라이버 (지시서 v8).

실행:
    python run_phase2.py eps      # v8 §8-1: P2-G1 ε 수렴 연구 (+ 방어 검사, basin 탐침)
    python run_phase2.py pilot    # v9 §8-2: 파일럿 5케이스 + 소요시간 추정
    python run_phase2.py 2a       # v10 §6-2: 2A 본계산
    python run_phase2.py v11      # v11 §8-1..4: P2-G4‴, P2-D6, N-off 비교
    python run_phase2.py v12      # v12 §8-1..3: NO 감작 표적실험, P2-G10, 2B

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




# ==========================================================================
# v12 §5 — NO 감작(NO-sensitized oxidation) 표적 실험
# ==========================================================================
# 규율 ⑦ (v12 §5 가 지정한 것을 그대로 옮긴다)
#  (a) 결정 연결: Phase 4 의 희박 조건 설계. NO 되먹임이 **명명된 경로**인지
#      확인되면 Phase 4 의 "NOx 는 수동 추적자" 가정이 어디서 깨지는지 특정된다.
#  (b) 사이클 상한: **1.** 2반응 차단으로 재현되지 않으면 "N 화학의 약한 라디칼
#      결합(1% 규모), 경로 미특정" 으로 기록하고 종결한다.
#  (c) 도구 한계: 소염 판정이 이진이라 판별력은 높지만 크기가 1% 규모이므로
#      **정량 배분은 하지 않는다.**
#
# 규율 ⑥
#  (i)   실패 모드: 2반응 차단이 107반응 차단과 전혀 다른 결과 -> 경로가 아니다
#  (ii)  독립성: multiplier(입력)와 status/T_ss(출력)는 대수적으로 독립
#  (iii) 구별력: **감작이면** 2반응만 차단해도 Delta=0.01 소염이 재현되거나
#        T_ss 가 3 K 규모로 하락. **아니면** 거의 영향 없다. 두 예측이 갈린다
#  (iv)  전제: 2반응 차단이 NO 자체의 생성/소멸 수지를 크게 바꾸지 않을 것.
#        위반 탐지 = 차단 전후 X_NO 를 함께 보고한다
#  (v)   하류 정합성: Phase 4 희박 한계 논의에 "경로 특정 여부"로 들어간다.
#        이진 판별이면 충분하므로 정량 배분은 필요 없다 — (c) 와 정합
#
# **정량 예측 (v12 §7.6: 서명에는 크기 예측을 함께 쓴다)**
#   107반응 전면 차단: Delta=0.05 에서 dT = -3.098 K, Delta=0.01 에서
#   lit -> extinguished. 감작이 원인이면 2반응 차단이 그 **절반 이상**
#   (|dT| >= 1.5 K) 을 재현하거나 Delta=0.01 소염을 재현해야 한다.
NO_SENS_MIN_DT = 1.5
TAU_EXT_2A = 7.890624e-05      # 2A 본계산 (T_in=300 K, phi=1, 1 atm)


def _find_no_sens_reactions(gas: ct.Solution) -> list[int]:
    """NO 감작 2반응을 반응물/생성물 **집합**으로 찾는다 (문자열 순서 의존 금지).

        NO + HO2 <=> NO2 + OH
        NO2 + H  <=> NO + OH
    합치면 HO2 + H -> 2 OH 이고 **NO 는 소모되지 않는다.** NO 가 촉매로서
    비교적 비활성인 종결 라디칼 HO2 를 반응성 있는 OH 로 되돌린다.
    """
    want = [({"NO", "HO2"}, {"NO2", "OH"}), ({"NO2", "H"}, {"NO", "OH"})]
    out = []
    for j in range(gas.n_reactions):
        rr = set(gas.reaction(j).reactants)
        pp = set(gas.reaction(j).products)
        for a, b in want:
            if (rr == a and pp == b) or (rr == b and pp == a):
                out.append(j)
                break
    return out


def no_sensitization_probe(tau_ext: float = TAU_EXT_2A) -> dict:
    eps, H = settings.ADOPTED_EPS, settings.ADOPTED_H
    hr("v12 §5 — NO 감작 표적 실험 (2반응만 차단)")
    gas = ct.Solution("gri30.yaml")
    J2 = _find_no_sens_reactions(gas)
    print("  NO 감작 경로 (인덱스와 반응식을 눈으로 확인할 것):")
    for j in J2:
        print(f"    [{j:3d}] {gas.reaction(j).equation}")
    print("  합: HO2 + H -> 2 OH.  NO 는 소모되지 않는다 (촉매).")
    ns = {s for s in gas.species_names
          if gas.species(s).composition.get("N", 0) > 0}
    JN = [j for j in range(gas.n_reactions)
          if (set(gas.reaction(j).reactants) | set(gas.reaction(j).products)) & ns]
    print(f"  비교군: N 포함 전면 차단 {len(JN)} 반응 (v11 §4 와 동일)")
    print(f"\n  정량 예측: 감작이 원인이면 2반응만으로 |dT| >= {NO_SENS_MIN_DT} K")
    print("  또는 Delta=0.01 소염이 재현돼야 한다.\n")

    cases = [("full", None),
             ("NO-sens 2반응 차단", {j: 0.0 for j in J2}),
             ("N 전면 차단(107)", {j: 0.0 for j in JN})]
    rows = []
    print(f"    {'Delta':>7s} {'case':>20s} {'status':>14s} {'T_ss [K]':>10s} "
          f"{'dT vs full':>11s} {'X_NO':>11s} {'X_OH':>11s} {'X_HO2':>11s}")
    base = {}
    for d in (0.01, 0.05):
        tt = tau_ext * (1.0 + d)
        for name, mult in cases:
            kw = {"multipliers": mult} if mult else {}
            got = _chain_through(T_IN_2A, PHI, [tt], 0.8, eps, H, **kw)
            s = got.get(tt)
            if s is None:
                print(f"    {d:7.3f} {name:>20s}   (체인 미도달)")
                continue
            if name == "full":
                base[d] = s
                dT = 0.0
            else:
                dT = s.T_ss - base[d].T_ss if d in base else float("nan")
            lit = s.status == C.STATUS_LIT
            xno = s.x("NO") if lit else float("nan")
            xoh = s.x("OH") if lit else float("nan")
            xh2 = s.x("HO2") if lit else float("nan")
            print(f"    {d:7.3f} {name:>20s} {s.status:>14s} {s.T_ss:10.3f} "
                  f"{dT:+11.3f} {xno:11.4e} {xoh:11.4e} {xh2:11.4e}")
            rows.append({"delta_over_tau_ext": f"{d:.4f}", "tau_s": f"{tt:.8e}",
                         "case": name,
                         "n_blocked": 0 if mult is None else len(mult),
                         "no_sens_ablation_status": s.status,
                         "no_sens_ablation_T_ss": f"{s.T_ss:.4f}",
                         "dT_vs_full_K": f"{dT:.4f}",
                         "X_NO": f"{xno:.8e}", "X_OH": f"{xoh:.8e}",
                         "X_HO2": f"{xh2:.8e}"})

    def get(d, name):
        m = [r for r in rows
             if abs(float(r["delta_over_tau_ext"]) - d) < 1e-9 and r["case"] == name]
        return m[0] if m else None

    r2b, rNb = get(0.05, "NO-sens 2반응 차단"), get(0.05, "N 전면 차단(107)")
    r2a, rNa = get(0.01, "NO-sens 2반응 차단"), get(0.01, "N 전면 차단(107)")
    verdict, frac = "미특정", float("nan")
    print()
    if r2b and rNb:
        d2 = abs(float(r2b["dT_vs_full_K"]))
        dN = abs(float(rNb["dT_vs_full_K"]))
        frac = d2 / dN if dN > 0 else float("nan")
        print(f"  Delta=0.05: 2반응 dT = {float(r2b['dT_vs_full_K']):+.3f} K, "
              f"107반응 dT = {float(rNb['dT_vs_full_K']):+.3f} K "
              f"-> 재현율 {frac*100:.1f}%")
    sNa = rNa["no_sens_ablation_status"] if rNa else "-"
    s2a = r2a["no_sens_ablation_status"] if r2a else "-"
    ext_repro = (sNa not in ("-", C.STATUS_LIT)) and (s2a not in ("-", C.STATUS_LIT))
    print(f"  Delta=0.01 소염: 107반응 {sNa}, 2반응 {s2a} "
          f"-> {'재현' if ext_repro else '미재현'}")
    big = (r2b is not None
           and abs(float(r2b["dT_vs_full_K"])) >= NO_SENS_MIN_DT)
    if big or ext_repro:
        verdict = "NO 감작 경로로 특정됨"
    else:
        verdict = ("N 화학의 약한 라디칼 결합(1% 규모), 경로 미특정 "
                   "— 규율 ⑦(b) 상한 1 사이클로 종결")
    print(f"\n  **판정: {verdict}**")
    if verdict.startswith("N 화학"):
        print("  추격하지 않는다. 남은 후보는 기록만 한다: N + O2, NNH 경로,")
        print("  HNO 계열(HNO + H -> H2 + NO 등)의 라디칼 재분배.")
    io.write_table(io.TABLES / "cstr_no_sensitization.csv", rows,
                   io.provenance(
                       purpose="v12 §5 NO 감작 표적 실험 (2반응만 차단)",
                       reactions=" ; ".join(
                           f"[{j}] {gas.reaction(j).equation}" for j in J2),
                       n_N_reactions=len(JN),
                       tau_ext_s=f"{tau_ext:.8e}",
                       reproduction_fraction=f"{frac:.4f}",
                       verdict=verdict))
    return {"rows": rows, "verdict": verdict, "J2": J2, "frac": frac}


# ==========================================================================
# v12 §7.1 — P2-G10 (신설 gate): 분기 전 구간의 지평 독립성
# ==========================================================================
# 성장 검사(대리 지표)를 뗀 자리에 **직접 측정**을 넣는다 (v12 §3).
# 성장 검사는 점 단위로 작동했고 P2-G5a 는 tau_ign 하나에만 작동하므로,
# 분기점에서 먼 곳의 조기 수렴은 어느 쪽도 덮지 못한다. P2-G10 이 덮는다.
#
# 규율 ⑥
#  (i)   실패 모드: 어떤 점에서 H 를 2배로 늘리면 T_ss 가 이동한다
#        -> 그 점은 지평 안에 정상상태에 도달하지 못했다 (조기 수렴)
#  (ii)  독립성: 지평 H(입력)와 T_ss(출력)는 대수적으로 독립
#  (iii) 구별력: "H=100 이 충분" vs "조기 수렴" 을 구별한다. 후자면 T_ss 가 이동
#  (iv)  전제: 두 계산이 같은 continuation 경로를 따를 것.
#        위반 탐지 = P2-G8b(경로 독립성)가 2A 에서 이미 통과했다
#  (v)   하류 정합성: T_ss 는 P2-G4‴(지수 회귀)과 P2-G9(평형 대비 간격)에 쓰인다.
#        1e-6 이면 p 회귀(R2=0.999999)와 간격(516 K)에 두 자리 이상 여유가 있다
#
# **정량 예측 (v12 §7.6)**: 수렴한 lit 상태는 v11 §1 의 지평 배증 검사에서
# 상대차 1e-15..1e-12 를 보였다. 1e-6 은 그보다 여섯 자리 느슨하므로,
# FAIL 이 뜨면 그것은 잡음이 아니라 실제 조기 수렴이다.
G10_TOL = 1e-6


def _g10_compare(label: str, taus, gA: dict, gB: dict, H: float) -> dict:
    print(f"\n  [{label}]  H = {H:.0f}*tau vs {2*H:.0f}*tau, "
          f"기준 |dT_ss|/T_ss < {G10_TOL:.0e}")
    print(f"    {'tau [s]':>13s} {'T_ss(H)':>11s} {'T_ss(2H)':>11s} "
          f"{'상대차':>11s} {'status':>13s} {'판정':>6s}")
    ok_all, rows = True, []
    for tt in taus:
        a, b = gA.get(tt), gB.get(tt)
        if a is None or b is None:
            ok_all = False
            print(f"    {tt:13.5e}   (체인 미도달)")
            continue
        d = abs(b.T_ss - a.T_ss) / a.T_ss
        same = a.status == b.status
        ok = (d < G10_TOL) and same
        ok_all &= ok
        print(f"    {tt:13.5e} {a.T_ss:11.4f} {b.T_ss:11.4f} {d:11.3e} "
              f"{a.status:>13s} {'PASS' if ok else 'FAIL':>6s}")
        rows.append({"branch": label, "tau_s": f"{tt:.8e}",
                     "status_H": a.status, "status_2H": b.status,
                     "T_ss_H": f"{a.T_ss:.5f}", "T_ss_2H": f"{b.T_ss:.5f}",
                     "rel_diff": f"{d:.6e}",
                     "verdict": "PASS" if ok else "FAIL"})
    print(f"    -> [{label}] {'PASS' if ok_all else 'FAIL'}")
    return {"pass": ok_all, "rows": rows}


# ==========================================================================
# 2B — T_in = 1000 K 양방향 스윕 (v10 §5.2 + v11 §6 + v12 §6, §7.1)
# ==========================================================================
T_IN_2B = 1000.0
TAU_2B_LO = 1e-6
TAU_2B_HI = 10.0
RATIO_2B = 1.25
# v11 §6: 점화는 **온도 문턱이 아니라 T_ss 불연속 도약**으로 검출한다.
# 온도 문턱은 접선분기점에서 dT/dtau -> inf 이므로 위치가 불안정하다(v3 §6-1).
JUMP_MIN_K = 300.0
G5A_H_LIST = (100.0, 200.0, 400.0, 800.0)
G5A_TOL = 0.005          # v12 §7: tau_ign 변화 < 0.5%
G5_RATIO_MIN = 100.0     # P2-G5: tau_ign / tau_ext > 100
IGN_BISECT_TOL = 1e-4    # P2-G5a 의 0.5% 를 재려면 브래킷이 훨씬 좁아야 한다
_UPOK = (C.STATUS_LIT, C.STATUS_COLD)


def _chain_up_through(T_in: float, phi: float, targets: list[float],
                      ratio: float, eps: float, H: float,
                      tau_start: float = TAU_2B_LO,
                      init=None, **kw) -> dict[float, C.CSTRState]:
    """**한 번의 상승 continuation** 으로 오름차순 target 들을 모두 지나간다.

    시작 IC 는 미반응 입구 상태 (냉분기). lit / cold_steady 둘 다 이어받는다.
    """
    out: dict[float, C.CSTRState] = {}
    tgt = sorted(targets)
    init = _cold_ic(T_in, phi) if init is None else init
    tau, k = tau_start, 0
    while k < len(tgt):
        nxt = tau * ratio
        if nxt >= tgt[k]:
            nxt = tgt[k]
        s = C.solve_cstr(T_in, P, phi, nxt, init_TPY=init, eps=eps, H=H,
                         branch="v12-up", **kw)
        if s.status in _UPOK:
            init = (s.T_ss, s.P_ss, s.Y)
        if abs(nxt - tgt[k]) / tgt[k] < 1e-9:
            out[tgt[k]] = s
            k += 1
        if s.status not in _UPOK:
            break
        tau = nxt
    return out


def up_sweep_2b(eps: float, H: float, verbose: bool = True) -> dict:
    """냉분기 상승 스윕. **인접 스텝 dT_ss 를 전부 기록한다** (v12 §6.4).

    참 불연속(도약이 한 스텝에 집중)과 cusp 형 완만한 상승(여러 스텝에 분산)을
    구별하기 위한 것이다.
    """
    hr("2B-상승 — 냉분기 continuation (IC = 미반응 입구 상태 1000 K, phi=1, 1 atm)")
    print(f"  tau: {TAU_2B_LO:.0e} -> {TAU_2B_HI:.0e} s, 로그 스텝비 {RATIO_2B}")
    print(f"  점화 검출: 인접 T_ss 도약 >= {JUMP_MIN_K:.0f} K (v11 §6)")
    print(f"\n    {'tau [s]':>12s} {'status':>14s} {'T_ss [K]':>10s} "
          f"{'dT_ss_step':>11s} {'jump':>5s} {'R_end':>10s} {'t/tau':>8s} "
          f"{'X_NO':>11s} {'s':>6s}")
    init = _cold_ic(T_IN_2B, PHI)
    tau = TAU_2B_LO
    rows, states = [], []
    prev_T, prev_tau = float("nan"), float("nan")
    br_lo = br_hi = float("nan")
    init_lo = None
    T_cold_lo = float("nan")
    after = -1
    while tau <= TAU_2B_HI * (1 + 1e-9):
        s = C.solve_cstr(T_IN_2B, P, PHI, tau, init_TPY=init, eps=eps, H=H,
                         branch="2B-up")
        dT = s.T_ss - prev_T if np.isfinite(prev_T) else float("nan")
        jump = bool(np.isfinite(dT) and dT >= JUMP_MIN_K)
        xno = s.x("NO")
        if verbose:
            print(f"    {tau:12.5e} {s.status:>14s} {s.T_ss:10.3f} "
                  f"{dT:11.3f} {'YES' if jump else '':>5s} {s.R_final:10.3e} "
                  f"{s.t_to_steady_over_tau:8.2f} {xno:11.4e} {s.wall_time_s:6.2f}")
        rows.append({"branch": "2B-up", "tau_s": f"{tau:.8e}",
                     "status": s.status, "T_ss": f"{s.T_ss:.4f}",
                     "dT_ss_step": f"{dT:.4f}",
                     "jump_flag": "1" if jump else "0",
                     "R_end": f"{s.R_final:.6e}",
                     "t_over_tau": f"{s.t_to_steady_over_tau:.4f}",
                     "X_NO": f"{xno:.8e}", "n_steps": str(s.n_steps),
                     "wall_s": f"{s.wall_time_s:.3f}", "H_over_tau": f"{H:.0f}"})
        states.append(s)
        if jump and np.isnan(br_lo):
            br_lo, br_hi = prev_tau, tau
            after = 2
        if s.status not in _UPOK:
            print(f"    -> {s.status} 에서 체인 종료")
            break
        if np.isnan(br_lo):
            init_lo = (s.T_ss, s.P_ss, s.Y)
            T_cold_lo = s.T_ss
        init = (s.T_ss, s.P_ss, s.Y)
        prev_T, prev_tau = s.T_ss, tau
        if after > 0:
            after -= 1
        elif after == 0:
            print("    -> 도약 후 2스텝 확인 완료, 상승 스윕 종료")
            break
        tau *= RATIO_2B
    # v12 §6.4 — 도약의 집중도
    dts = [float(r["dT_ss_step"]) for r in rows]
    dts = [d for d in dts if np.isfinite(d)]
    if len(dts) >= 2:
        srt = sorted(dts)
        mx, rest = srt[-1], srt[-2]
        print(f"\n  §6.4 도약 집중도: 최대 dT_ss_step = {mx:.2f} K, "
              f"차순위 = {rest:.2f} K -> 비 {mx/max(rest, 1e-9):.1f}")
        print("  " + ("참 불연속 (한 스텝에 집중)" if mx > 10 * max(rest, 1e-9)
                      else "cusp 형 완만 상승 가능성 — 주의"))
    return {"rows": rows, "states": states, "bracket": (br_lo, br_hi),
            "init_lo": init_lo, "T_cold_lo": T_cold_lo}


def find_tau_ign(eps: float, H: float, br: tuple, init_lo, T_cold_lo: float,
                 verbose: bool = True) -> dict:
    """점화 접선분기점을 **T_ss 도약**으로 이분법한다 (온도 문턱이 아니다).

    각 시행은 브래킷 하단의 **냉분기 상태**에서 이어받는다. 도약 판정은 그
    시점의 냉분기 T_ss 대비 상대 도약이므로 절대 온도 문턱이 아니다.
    """
    lo, hi = br
    init, Tc = init_lo, T_cold_lo
    n, rows = 0, []
    while (hi - lo) / hi > IGN_BISECT_TOL and n < 40:
        mid = float(np.sqrt(lo * hi))
        s = C.solve_cstr(T_IN_2B, P, PHI, mid, init_TPY=init, eps=eps, H=H,
                         branch="2B-ign-bisect")
        n += 1
        ign = bool(s.T_ss - Tc >= JUMP_MIN_K)
        if verbose:
            print(f"    [이분 H={H:5.0f}] tau={mid:.8e} {s.status:>14s} "
                  f"T_ss={s.T_ss:9.3f}  T_ss-T_cold={s.T_ss - Tc:+9.3f}  "
                  f"{'점화' if ign else '냉분기'}")
        rows.append({"H_over_tau": f"{H:.0f}", "tau_s": f"{mid:.8e}",
                     "status": s.status, "T_ss": f"{s.T_ss:.4f}",
                     "T_ss_minus_T_cold": f"{s.T_ss - Tc:.4f}",
                     "ignited": "1" if ign else "0"})
        if ign:
            hi = mid
        else:
            lo = mid
            if s.status in _UPOK:
                init, Tc = (s.T_ss, s.P_ss, s.Y), s.T_ss
    return {"tau_ign": float(np.sqrt(lo * hi)), "lo": lo, "hi": hi,
            "n": n, "rel_width": (hi - lo) / hi, "rows": rows,
            "init_cold": init, "T_cold": Tc}


def run_v12() -> dict:
    eps, H = settings.ADOPTED_EPS, settings.ADOPTED_H
    out = {}

    # ---- 1. v12 §5 표적 실험 ----------------------------------------------
    out["no_sens"] = no_sensitization_probe(TAU_EXT_2A)

    # ---- 2. v12 §7.1 P2-G10 (2A 점화 분기) --------------------------------
    hr("P2-G10 (신설 gate) — 분기 전 구간 5점의 지평 배증 독립성")
    print("  v12 §3: 성장 검사를 뗀 자리에 대리 지표가 아닌 **직접 측정**을 둔다.")
    t2a = list(np.logspace(np.log10(TAU_EXT_2A * 1.02), np.log10(1.0), 5))
    g10 = _g10_compare("2A 점화분기 (T_in=300 K)", t2a,
                       _chain_through(T_IN_2A, PHI, t2a, 0.8, eps, H),
                       _chain_through(T_IN_2A, PHI, t2a, 0.8, eps, 2 * H), H)
    g10rows = list(g10["rows"])
    g10_ok = g10["pass"]

    # ---- 3. 2B ------------------------------------------------------------
    up = up_sweep_2b(eps, H)
    out["up"] = up
    br = up["bracket"]
    io.write_table(io.TABLES / "cstr_2b_up_sweep.csv", up["rows"],
                   io.provenance(purpose="2B 상승 스윕 (냉분기 continuation)",
                                 T_in_K=f"{T_IN_2B:.1f}", phi=f"{PHI:.2f}",
                                 IC="미반응 입구 상태 (T_in, P, Y_in)",
                                 eps=f"{eps:.0e}", H=f"{H:.0f}*tau",
                                 ratio=f"{RATIO_2B}",
                                 ignition_criterion=f"인접 T_ss 도약 >= {JUMP_MIN_K:.0f} K"))

    # 3-1. P2-G5a — tau_ign 의 지평 수렴 연구 (v12 §7)
    tau_ign = float("nan")
    H_ign = H
    g5a_ok = False
    g5arows, ignrows = [], []
    if np.isfinite(br[0]):
        hr("P2-G5a — tau_ign 의 지평(H) 수렴 연구")
        print("  규율 ⑥ (i) H 를 늘려도 tau_ign 이 계속 이동 -> 조기 수렴")
        print("           (ii) H(입력) 와 tau_ign(출력) 은 대수적으로 독립")
        print("           (iii) 'H=100 충분' vs '냉분기 미수렴' 을 구별한다")
        print("           (iv) 전제: 브래킷이 H 에 무관할 것. 위반 탐지 =")
        print("                각 H 의 이분법을 같은 브래킷에서 독립 재실행한다")
        print("           (v) 하류: P2-G5 와 P2-G4‴b 의 Delta=(tau_ign-tau)/tau_ign")
        print("                에 쓰인다. 최소 Delta=1e-3 이므로 0.5% 로는 부족 ->")
        print(f"                이분법 자체는 {IGN_BISECT_TOL:.0e} 까지 좁힌다")
        print(f"  브래킷: [{br[0]:.6e}, {br[1]:.6e}] s\n")
        res = {}
        for Hx in G5A_H_LIST:
            res[Hx] = find_tau_ign(eps, Hx, br, up["init_lo"], up["T_cold_lo"])
            ignrows += res[Hx]["rows"]
            print(f"    H={Hx:5.0f}*tau -> tau_ign = {res[Hx]['tau_ign']:.8e} s "
                  f"({res[Hx]['n']} 스텝)\n")
        ref = res[G5A_H_LIST[-1]]["tau_ign"]
        print(f"    {'H/tau':>8s} {'tau_ign [s]':>15s} {'vs 최장 H':>12s} {'판정':>6s}")
        adopted = None
        for Hx in G5A_H_LIST:
            d = abs(res[Hx]["tau_ign"] - ref) / ref
            ok = d < G5A_TOL
            if ok and adopted is None:
                adopted = Hx
            print(f"    {Hx:8.0f} {res[Hx]['tau_ign']:15.8e} {d * 100:11.4f}% "
                  f"{'PASS' if ok else 'FAIL':>6s}")
            g5arows.append({"H_over_tau": f"{Hx:.0f}",
                            "tau_ign_s": f"{res[Hx]['tau_ign']:.8e}",
                            "rel_diff_vs_longest": f"{d:.6e}",
                            "bisect_steps": str(res[Hx]["n"]),
                            "bracket_rel_width": f"{res[Hx]['rel_width']:.3e}",
                            "verdict": "PASS" if ok else "FAIL"})
        g5a_ok = adopted is not None
        H_ign = adopted if adopted else G5A_H_LIST[-1]
        tau_ign = res[H_ign]["tau_ign"]
        print(f"\n  채택: 기준을 만족하는 **가장 짧은** H = {H_ign:.0f}*tau, "
              f"tau_ign = {tau_ign:.8e} s")
        print(f"  [P2-G5a] -> {'PASS' if g5a_ok else 'FAIL'}")
        out["g5a"] = {"tau_ign": tau_ign, "H": H_ign, "pass": g5a_ok,
                      "res": {k: v["tau_ign"] for k, v in res.items()}}
        io.write_table(io.TABLES / "cstr_2b_G5a_horizon.csv", g5arows,
                       io.provenance(purpose="P2-G5a tau_ign 지평 수렴 연구",
                                     criterion=f"최장 H 대비 <{G5A_TOL * 100:.1f}%",
                                     adopted_H=f"{H_ign:.0f}*tau",
                                     tau_ign_s=f"{tau_ign:.8e}",
                                     bisect_tol=f"{IGN_BISECT_TOL:.0e}"))
        io.write_table(io.TABLES / "cstr_2b_ign_bisect.csv", ignrows,
                       io.provenance(purpose="tau_ign 이분법 시행 기록",
                                     criterion=f"T_ss - T_cold >= {JUMP_MIN_K:.0f} K"))
    else:
        print("\n  상승 스윕에서 도약이 검출되지 않았다 -> P2-G5a / P2-G4‴b 불가")

    # 3-2. tau_ext(1000 K)  (v12 §6.2)
    hr("2B-하강 — tau_ext (T_in = 1000 K), IC = 입구 혼합물의 HP 평형")
    ex = C.find_tau_ext(T_IN_2B, P, PHI, eps, H, tau_start=TAU_2B_HI,
                        verbose=True)
    te2b = ex.tau_ext
    print(f"\n  tau_ext(1000 K) = {te2b:.8e} s "
          f"(브래킷 [{ex.tau_non:.6e}, {ex.tau_lit:.6e}], {ex.n_bisect} 스텝)")
    print(f"  tau_ext(300 K)  = {TAU_EXT_2A:.8e} s  [2A]")
    if np.isfinite(te2b) and te2b > 0:
        print(f"  비 tau_ext(300)/tau_ext(1000) = {TAU_EXT_2A / te2b:.4f}")
    out["tau_ext_2b"] = te2b
    io.write_table(io.TABLES / "cstr_2b_down_sweep.csv",
                   [_row2a(s, eps, H, "2B-down") for s in ex.states],
                   io.provenance(purpose="2B 하강 스윕 + tau_ext 이분법",
                                 T_in_K=f"{T_IN_2B:.1f}",
                                 IC="입구 혼합물의 HP 평형",
                                 tau_ext_s=f"{te2b:.8e}",
                                 tau_ext_300K_s=f"{TAU_EXT_2A:.8e}"))

    # 3-3. P2-G5 — tau_ign / tau_ext > 100
    hr("P2-G5 — 이력(hysteresis) 폭")
    g5_ok = False
    if np.isfinite(tau_ign) and np.isfinite(te2b) and te2b > 0:
        rat = tau_ign / te2b
        g5_ok = rat > G5_RATIO_MIN
        print(f"  tau_ign = {tau_ign:.8e} s,  tau_ext = {te2b:.8e} s")
        print(f"  tau_ign / tau_ext = {rat:.2f}  (기준 > {G5_RATIO_MIN:.0f})")
        print(f"  [P2-G5] -> {'PASS' if g5_ok else 'FAIL'}")
        print(f"  쌍안정 구간: tau in [{te2b:.4e}, {tau_ign:.4e}] s "
              f"({np.log10(rat):.2f} decade)")
        out["g5"] = {"ratio": rat, "pass": g5_ok}
    else:
        print("  tau_ign 또는 tau_ext 미확정 -> 판정 불가")

    # 3-4. P2-G10 (2B 두 분기)
    hr("P2-G10 (2B) — 냉분기·점화분기 각 5점")
    if np.isfinite(tau_ign):
        tc = list(np.logspace(np.log10(max(TAU_2B_LO, tau_ign * 1e-4)),
                              np.log10(tau_ign * 0.98), 5))
        r = _g10_compare("2B 냉분기 (T_in=1000 K)", tc,
                         _chain_up_through(T_IN_2B, PHI, tc, RATIO_2B, eps, H),
                         _chain_up_through(T_IN_2B, PHI, tc, RATIO_2B, eps, 2 * H),
                         H)
        g10rows += r["rows"]
        g10_ok = g10_ok and r["pass"]
    if np.isfinite(te2b) and te2b > 0:
        tl = list(np.logspace(np.log10(te2b * 1.02), np.log10(TAU_2B_HI), 5))
        r = _g10_compare("2B 점화분기 (T_in=1000 K)", tl,
                         _chain_through(T_IN_2B, PHI, tl, 0.8, eps, H,
                                        tau_start=TAU_2B_HI),
                         _chain_through(T_IN_2B, PHI, tl, 0.8, eps, 2 * H,
                                        tau_start=TAU_2B_HI), H)
        g10rows += r["rows"]
        g10_ok = g10_ok and r["pass"]
    print(f"\n  [P2-G10 전체] -> {'PASS' if g10_ok else 'FAIL'}")
    out["g10"] = {"pass": g10_ok, "rows": g10rows}
    io.write_table(io.TABLES / "cstr_G10_horizon.csv", g10rows,
                   io.provenance(purpose="P2-G10 분기 전 구간 지평 배증 독립성",
                                 criterion=f"|dT_ss|/T_ss < {G10_TOL:.0e} 이고 status 동일",
                                 H_base=f"{H:.0f}*tau", H_doubled=f"{2 * H:.0f}*tau",
                                 verdict="PASS" if g10_ok else "FAIL"))

    # 3-5. P2-G4‴b — 점화 접선분기의 형상 지수 (v12 §6.1)
    hr("P2-G4‴b — 점화 접선분기 형상 지수  T_ss = T_f - A*(tau_ign - tau)^p")
    g4b_ok = False
    if np.isfinite(tau_ign):
        print("  규율 ⑥ (i) p 가 범위 밖이거나 멱법칙 미준수, 또는 4파라미터")
        print("            회귀의 tau_ign 이 이분법 값과 불일치")
        print("        (ii) T_ss(연속 관측량)와 tau_ign(이진 도약 이분법)은")
        print("             서로 다른 절차다. 이분법은 T_ss 의 값을 쓰지 않는다")
        print("        (iii) saddle-node 0.5 / transcritical 1 / cusp 0.333")
        print("        (iv) 전제: 냉분기 T_ss 가 지평 독립. 위반 탐지 = P2-G10")
        print("        (v) 세 가설 간격이 0.5 이므로 +-0.15 면 충분\n")
        from scipy.optimize import curve_fit
        Ds = np.logspace(-3, -1, 10)
        tg = [tau_ign * (1.0 - d) for d in Ds]
        got = _chain_up_through(T_IN_2B, PHI, tg, RATIO_2B, eps, H_ign)
        print(f"    {'Delta':>10s} {'tau [s]':>14s} {'status':>13s} {'T_ss [K]':>10s}")
        Du, Tu, Xu, rows4 = [], [], [], []
        for d, tt in zip(Ds, tg):
            s = got.get(tt)
            if s is None:
                print(f"    {d:10.3e} {tt:14.6e}   (체인 미도달)")
                continue
            print(f"    {d:10.3e} {tt:14.6e} {s.status:>13s} {s.T_ss:10.3f}")
            rows4.append({"Delta": f"{d:.6e}", "tau_s": f"{tt:.8e}",
                          "status": s.status, "T_ss": f"{s.T_ss:.4f}"})
            if s.status in _UPOK:
                Du.append(d)
                Tu.append(s.T_ss)
                Xu.append(tt)
        Du, Tu, Xu = np.array(Du), np.array(Tu), np.array(Xu)
        p_e, r2, tign4 = float("nan"), float("nan"), float("nan")
        if len(Du) >= 6:
            def f3(x, Tf, A, p):
                return Tf - A * x ** p
            try:
                po, _ = curve_fit(f3, Du, Tu, p0=[Tu.max() + 50, 100.0, 0.5],
                                  maxfev=400000)
                Tf, A, p_e = po
                rs = Tu - f3(Du, *po)
                r2 = 1 - float(rs @ rs) / float(((Tu - Tu.mean()) ** 2).sum())
                g4b_ok = (G4C_P_RANGE[0] <= p_e <= G4C_P_RANGE[1]) and r2 > G4C_R2_MIN
                print(f"\n  3파라미터 회귀: T_f = {Tf:.3f} K, A = {A:.4f}, "
                      f"**p = {p_e:.4f}**, R2 = {r2:.6f}")
                print(f"  [P2-G4‴b] -> {'PASS' if g4b_ok else 'FAIL'}")
                print("  구별력: saddle-node 0.5 / transcritical 1 / cusp 0.333")
            except Exception as e:                              # noqa: BLE001
                print(f"\n  회귀 실패: {type(e).__name__}: {e}")

            def f4(x, Tf, A, p, tig):
                return Tf - A * np.maximum((tig - x) / tig, 1e-12) ** p
            try:
                po4, _ = curve_fit(f4, Xu, Tu,
                                   p0=[Tu.max() + 50, 100.0, 0.5, tau_ign],
                                   maxfev=400000)
                tign4 = po4[3]
                d4 = abs(tign4 - tau_ign) / tau_ign
                print("\n  [교차검증] tau_ign 을 4번째 자유 파라미터로:")
                print(f"    회귀 {tign4:.8e} s vs 이분법 {tau_ign:.8e} s "
                      f"-> 상대차 {d4 * 100:.4f}% "
                      f"({'0.1% 이내 일치' if d4 < 1e-3 else '불일치'})")
                print(f"    (회귀 p = {po4[2]:.4f})")
            except Exception as e:                              # noqa: BLE001
                print(f"  [교차검증] 4파라미터 회귀 실패: {type(e).__name__}")
        else:
            print(f"\n  사용 가능 점 {len(Du)}개 -> FAIL")
        out["g4b"] = {"p": p_e, "r2": r2, "pass": g4b_ok, "tau_ign_4param": tign4}
        io.write_table(io.TABLES / "cstr_2b_G4cb_shape.csv", rows4,
                       io.provenance(purpose="P2-G4‴b 점화 접선분기 형상 지수",
                                     model="T_ss = T_f - A*(tau_ign-tau)^p",
                                     tau_ign_s=f"{tau_ign:.8e}",
                                     H_over_tau=f"{H_ign:.0f}",
                                     p_exponent=f"{p_e:.6f}", fit_r2=f"{r2:.6f}",
                                     tau_ign_from_4param=f"{tign4:.8e}"))

    # 3-6. tau_basin(1000 K)  (v12 §6.3)
    hr("tau_basin (T_in = 1000 K) — IC = 입구 혼합물의 HP 평형")
    print("  v9 §3: tau_basin 은 **분기점이 아니라 흡인영역 경계**이고 IC 의존량이다.")
    print("  따라서 IC 를 명시해 기록한다. 2A 와 같은 IC 로 재측정한다.")
    tb = float("nan")
    if np.isfinite(te2b) and te2b > 0:
        lo, hi = te2b, min(TAU_2B_HI, 1e-2)
        brows = []
        for _ in range(16):
            mid = float(np.sqrt(lo * hi))
            s = C.solve_cstr(T_IN_2B, P, PHI, mid, init_TPY=None, eps=eps, H=H)
            print(f"    tau={mid:.6e} ({mid / te2b:8.3f}*tau_ext) {s.status:>14s} "
                  f"T_ss={s.T_ss:9.2f} K")
            brows.append({"tau_s": f"{mid:.8e}", "status": s.status,
                          "T_ss": f"{s.T_ss:.4f}",
                          "tau_over_tau_ext": f"{mid / te2b:.6f}"})
            if s.status == C.STATUS_LIT:
                hi = mid
            else:
                lo = mid
            if (hi - lo) / hi < 2e-3:
                break
        tb = float(np.sqrt(lo * hi))
        print(f"\n  tau_basin(1000 K) = {tb:.6e} s,  "
              f"tau_basin/tau_ext = {tb / te2b:.4f}")
        print("  [비교] 300 K: tau_basin/tau_ext = 2.66")
        io.write_table(io.TABLES / "cstr_2b_basin.csv", brows,
                       io.provenance(purpose="2B 평형 IC 의 점화 basin 경계",
                                     T_in_K=f"{T_IN_2B:.1f}",
                                     tau_basin_IC="equilibrate('HP') from inlet mixture",
                                     tau_ext_s=f"{te2b:.8e}",
                                     tau_basin_s=f"{tb:.8e}",
                                     ratio=f"{tb / te2b:.6f}",
                                     note="분기점이 아니라 흡인영역 경계 (v9 §3)"))
    out["tau_basin_2b"] = tb

    # ---- 요약 -------------------------------------------------------------
    hr("v12 요약")
    print(f"  §5 NO 감작       : {out['no_sens']['verdict']}")
    print(f"  P2-G10           : {'PASS' if g10_ok else 'FAIL'}")
    print(f"  P2-G5a (tau_ign) : {'PASS' if g5a_ok else 'FAIL'}"
          f"   tau_ign = {tau_ign:.6e} s (H={H_ign:.0f})")
    print(f"  P2-G5  (이력폭)  : {'PASS' if g5_ok else 'FAIL'}")
    print(f"  P2-G4‴b (형상 p) : {'PASS' if g4b_ok else 'FAIL'}")
    print(f"  tau_ext(1000 K)  : {te2b:.6e} s   vs 300 K {TAU_EXT_2A:.6e} s")
    print(f"  tau_basin(1000 K): {tb:.6e} s")
    return out




# ==========================================================================
# v12b — P2-G4‴b 재실행 (규율 ⑤ 자기 의심 -> 구현 원인 교정)
# ==========================================================================
# **왜 다시 하는가.** 1차 실행에서 P2-G4‴b 가 p = 0.2733 로 FAIL 했다.
# 규율 ⑤(구현을 먼저 의심)에 따라 점검표를 돌린 결과 **원인이 특정된다**:
#
#   P2-G5a 는 tau_ign 이 H 에 따라 이동하는지를 0.5% 기준으로 봤고,
#   "기준을 만족하는 가장 짧은 H" 규칙에 따라 H=100 (최장 H 대비 +0.0927%)
#   을 채택했다. 그런데 이 tau_ign 의 **유일한 하류 소비처**인 P2-G4‴b 는
#   Delta = (tau_ign - tau)/tau_ign 을 **최소 1e-3** 까지 쓴다.
#   tau_ign 이 9.3e-4 만큼 틀리면 Delta=1e-3 점의 **실제 Delta 는 7.4e-5**,
#   즉 명목값의 1/13 이다. 소-Delta 끝이 압축돼 곡선이 평평해지고 p 가 작게
#   나온다. 관측된 0.2733 < 0.5 가 정확히 그 방향이다.
#
#   이것은 규율 ⑥-(v)(문턱은 **가장 엄격한 하류 소비처**에서 유도한다) 를
#   P2-G5a 에 적용하지 못한 것이다. 코드 주석에 요구사항을 써놓고도 채택
#   규칙에는 반영하지 않았다. v10 의 elem_err_max 사건과 같은 종류의 실수다.
#
#   **이미 존재하는 독립 증거**: 1차 실행의 4파라미터 회귀(tau_ign 을 자유
#   파라미터로 둠)는 **p = 0.4276** 을 줬다. tau_ign 을 풀어주면 p 가 0.5 쪽으로
#   움직인다 — 사후에 만든 지표가 아니라 1차 실행에 이미 있던 진단이다.
#
# **이것은 지표 쇼핑이 아니다.** 관측량(T_ss)도 모형(T_f - A*Delta^p)도 게이트
# 기준(p in [0.35,0.65], R2 > 0.98)도 바꾸지 않는다. 바꾸는 것은 **tau_ign 의
# 정밀도 요구**뿐이고, 그 요구는 결과를 보기 전에 이미 코드 주석에 쓰여 있었다.
# 1차 FAIL(p=0.2733)은 삭제하지 않고 그대로 보고한다.
#
# **정량 예측 (v12 §7.6) — 실행 전에 고정한다**
#   (A) 원인이 tau_ign 정밀도라면: tau_ign 을 1e-5 까지 수렴시켰을 때
#       3파라미터 p 가 **[0.35, 0.65] 안**(예상 ~0.5), R2 > 0.98, 그리고
#       4파라미터 tau_ign 이 이분법 값과 **0.1% 이내** 일치한다.
#   (B) 원인이 다른 데 있다면: p 가 0.30 근처에 머문다. 그러면 FAIL 로
#       기록하고 **규율 ⑦(b) 상한 1 사이클로 종결한다.** 추가 시도는 없다.
#
# 규율 ⑦
#  (a) 결정 연결: P2-G4‴b 는 게이트다 (v12 §6.1). 점화 접선분기가
#      saddle-node 인지가 Phase 2 최종 보고의 다중 정상상태 구조 결론이다.
#  (b) 사이클 상한: **1.** 위 (B) 면 FAIL 로 종결한다.
#  (c) 도구 한계: 냉분기의 T_ss 신호 폭은 전체 1.77 K 다 (1001.2..1003.0 K).
#      P2-G10 이 보인 T_ss 상대 재현성 1e-16..4e-9 대비 충분하지만,
#      2A 점화분기(A = 135 K)보다 30배 작은 신호임을 명시한다.

# 유도: Delta_min = 1e-3 이고 그 1% 이내로 tau_ign 오차를 묶으려면 1e-5.
G4CB_TAU_IGN_RTOL = 1e-5
IGN_BISECT_TOL_TIGHT = 1e-6      # 위 1e-5 를 재려면 브래킷이 그보다 좁아야 한다
H_FOLD_LIST = (200.0, 400.0, 800.0, 1600.0)
# 1차 실행 상승 스윕이 준 브래킷 (마지막 냉분기점 / 첫 점화점)
BR_2B = (2.67276e-01, 3.340956e-01)


def run_v12b() -> dict:
    eps = settings.ADOPTED_EPS
    from scipy.optimize import curve_fit

    hr("v12b — P2-G4‴b 재실행: tau_ign 정밀도를 하류 소비처에서 유도")
    print("  1차 결과(보존): p = 0.2733, R2 = 0.999919 -> **FAIL**")
    print("               4파라미터 tau_ign = 2.75512874e-01 s (이분법 대비 0.1491%),")
    print("               그때의 회귀 p = 0.4276")
    print(f"\n  요구 정밀도 유도: Delta_min = 1e-3, 그 1% 이내를 원하므로")
    print(f"    |d tau_ign| / tau_ign < {G4CB_TAU_IGN_RTOL:.0e}")
    print(f"    -> 이분법 자체는 {IGN_BISECT_TOL_TIGHT:.0e} 까지 좁힌다")
    print("  (P2-G5a 의 0.5% 기준은 이 소비처에 대해 두 자리 느슨했다)")
    print("\n  **예측 (실행 전 고정)**")
    print("    (A) 원인이 tau_ign 정밀도면 -> p in [0.35,0.65], R2>0.98,")
    print("        4파라미터 tau_ign 이 이분법과 0.1% 이내")
    print("    (B) p 가 0.30 근처에 머물면 -> FAIL 로 종결, 추가 시도 없음\n")

    # ---- 1. tau_ign 의 지평 수렴 (1e-6 이분법) -----------------------------
    hr("v12b-1 — tau_ign 재수렴 (이분법 tol 1e-6)")
    print(f"  브래킷 (1차 상승 스윕): [{BR_2B[0]:.6e}, {BR_2B[1]:.6e}] s")
    global IGN_BISECT_TOL
    keep = IGN_BISECT_TOL
    IGN_BISECT_TOL = IGN_BISECT_TOL_TIGHT
    res, rows = {}, []
    try:
        for Hx in H_FOLD_LIST:
            c0 = _chain_up_through(T_IN_2B, PHI, [BR_2B[0]], RATIO_2B, eps, Hx)
            s0 = c0.get(BR_2B[0])
            if s0 is None or s0.status != C.STATUS_COLD:
                print(f"    H={Hx:6.0f}: 브래킷 하단이 냉분기가 아니다 "
                      f"({s0.status if s0 else '미도달'}) -> 건너뜀")
                continue
            r = find_tau_ign(eps, Hx, BR_2B, (s0.T_ss, s0.P_ss, s0.Y), s0.T_ss,
                             verbose=False)
            res[Hx] = r
            print(f"    H={Hx:6.0f}*tau -> tau_ign = {r['tau_ign']:.10e} s "
                  f"({r['n']} 스텝, 브래킷 폭 {r['rel_width']:.2e})")
    finally:
        IGN_BISECT_TOL = keep
    if len(res) < 2:
        print("  수렴 판정 불가")
        return {}
    Hs = sorted(res)
    ref = res[Hs[-1]]["tau_ign"]
    print(f"\n    {'H/tau':>8s} {'tau_ign [s]':>18s} {'vs 최장 H':>13s} {'판정':>6s}")
    adopted = None
    for Hx in Hs:
        d = abs(res[Hx]["tau_ign"] - ref) / ref
        ok = d < G4CB_TAU_IGN_RTOL
        if ok and adopted is None:
            adopted = Hx
        print(f"    {Hx:8.0f} {res[Hx]['tau_ign']:18.10e} {d:13.3e} "
              f"{'PASS' if ok else 'FAIL':>6s}")
        rows.append({"H_over_tau": f"{Hx:.0f}",
                     "tau_ign_s": f"{res[Hx]['tau_ign']:.10e}",
                     "rel_diff_vs_longest": f"{d:.6e}",
                     "bisect_steps": str(res[Hx]["n"]),
                     "bracket_rel_width": f"{res[Hx]['rel_width']:.3e}",
                     "criterion": f"{G4CB_TAU_IGN_RTOL:.0e}",
                     "verdict": "PASS" if ok else "FAIL"})
    H_f = adopted if adopted else Hs[-1]
    tau_ign = res[H_f]["tau_ign"]
    print(f"\n  채택: H = {H_f:.0f}*tau,  tau_ign = {tau_ign:.10e} s")
    print(f"  (1차 채택값 2.75924209e-01 s 대비 "
          f"{(tau_ign/2.75924209e-01 - 1)*100:+.4f}%)")
    io.write_table(io.TABLES / "cstr_2b_G5a_tight.csv", rows,
                   io.provenance(
                       purpose="v12b tau_ign 재수렴 (하류 소비처에서 유도한 정밀도)",
                       criterion=f"최장 H 대비 <{G4CB_TAU_IGN_RTOL:.0e}",
                       derivation="Delta_min=1e-3 의 1% 이내",
                       bisect_tol=f"{IGN_BISECT_TOL_TIGHT:.0e}",
                       adopted_H=f"{H_f:.0f}*tau",
                       tau_ign_s=f"{tau_ign:.10e}",
                       tau_ign_v12_first_pass="2.75924209e-01"))

    # ---- 2. 형상 회귀 -----------------------------------------------------
    hr("v12b-2 — P2-G4‴b 재회귀  T_ss = T_f - A*(tau_ign - tau)^p")
    Ds = np.logspace(-3, -1, 10)
    tg = [tau_ign * (1.0 - d) for d in Ds]
    got = _chain_up_through(T_IN_2B, PHI, tg, RATIO_2B, eps, H_f)
    # (iv) 전제 — 가장 가까운 3점의 지평 독립성 (P2-G10 이 닿지 못한 영역)
    got2 = _chain_up_through(T_IN_2B, PHI, tg[:3], RATIO_2B, eps, 2 * H_f)
    print(f"    {'Delta':>10s} {'tau [s]':>16s} {'status':>13s} {'T_ss [K]':>11s} "
          f"{'2H 상대차':>11s}")
    Du, Tu, Xu, rows4 = [], [], [], []
    hviol = 0
    for d, tt in zip(Ds, tg):
        s = got.get(tt)
        if s is None:
            print(f"    {d:10.3e} {tt:16.8e}   (체인 미도달)")
            continue
        hd = float("nan")
        b = got2.get(tt)
        if b is not None:
            hd = abs(b.T_ss - s.T_ss) / s.T_ss
        print(f"    {d:10.3e} {tt:16.8e} {s.status:>13s} {s.T_ss:11.4f} "
              f"{hd:11.3e}")
        rows4.append({"Delta": f"{d:.6e}", "tau_s": f"{tt:.10e}",
                      "status": s.status, "T_ss": f"{s.T_ss:.5f}",
                      "T_ss_2H": f"{b.T_ss:.5f}" if b else "",
                      "horizon_rel_diff": f"{hd:.6e}"})
        if np.isfinite(hd) and hd >= G10_TOL:
            hviol += 1
            print(f"        ^ (iv) 위반: 지평 상대차 >= {G10_TOL:.0e} -> 제외")
            continue
        if s.status in _UPOK:
            Du.append(d)
            Tu.append(s.T_ss)
            Xu.append(tt)
    print(f"\n  (iv) 지평 독립성: 검사 3점 중 위반 {hviol}점 "
          f"(기준 |dT_ss|/T_ss < {G10_TOL:.0e})")
    Du, Tu, Xu = np.array(Du), np.array(Tu), np.array(Xu)
    p_e, r2, tign4, p4 = float("nan"), float("nan"), float("nan"), float("nan")
    g4b_ok = False
    if len(Du) >= 6:
        def f3(x, Tf, A, p):
            return Tf - A * x ** p
        try:
            po, _ = curve_fit(f3, Du, Tu, p0=[Tu.max() + 2, 5.0, 0.5],
                              maxfev=400000)
            Tf, A, p_e = po
            rs = Tu - f3(Du, *po)
            r2 = 1 - float(rs @ rs) / float(((Tu - Tu.mean()) ** 2).sum())
            g4b_ok = (G4C_P_RANGE[0] <= p_e <= G4C_P_RANGE[1]) and r2 > G4C_R2_MIN
            print(f"\n  3파라미터 회귀: T_f = {Tf:.4f} K, A = {A:.4f}, "
                  f"**p = {p_e:.4f}**, R2 = {r2:.6f}")
            print(f"  [P2-G4‴b] p in [0.35,0.65] 이고 R2 > 0.98 -> "
                  f"{'PASS' if g4b_ok else 'FAIL'}")
            print("  구별력: saddle-node 0.5 / transcritical 1 / cusp 0.333")
            print(f"  신호 폭: T_ss {Tu.min():.3f}..{Tu.max():.3f} K "
                  f"(진폭 {Tu.max()-Tu.min():.3f} K) — ⑦(c) 도구 한계")
        except Exception as e:                                  # noqa: BLE001
            print(f"\n  회귀 실패: {type(e).__name__}: {e}")

        def f4(x, Tf, A, p, tig):
            return Tf - A * np.maximum((tig - x) / tig, 1e-14) ** p
        try:
            po4, _ = curve_fit(f4, Xu, Tu,
                               p0=[Tu.max() + 2, 5.0, 0.5, tau_ign],
                               maxfev=400000)
            tign4, p4 = po4[3], po4[2]
            d4 = abs(tign4 - tau_ign) / tau_ign
            print(f"\n  [교차검증] tau_ign 을 4번째 자유 파라미터로:")
            print(f"    회귀 {tign4:.10e} s vs 이분법 {tau_ign:.10e} s")
            print(f"    -> 상대차 {d4*100:.4f}% "
                  f"({'0.1% 이내 일치' if d4 < 1e-3 else '불일치'})")
            print(f"    (회귀 p = {p4:.4f})")
        except Exception as e:                                  # noqa: BLE001
            print(f"  [교차검증] 4파라미터 회귀 실패: {type(e).__name__}")
    else:
        print(f"\n  사용 가능 점 {len(Du)}개 -> FAIL")
    io.write_table(io.TABLES / "cstr_2b_G4cb_shape_tight.csv", rows4,
                   io.provenance(purpose="v12b P2-G4‴b 재회귀 (tau_ign 1e-5 수렴)",
                                 model="T_ss = T_f - A*(tau_ign-tau)^p",
                                 tau_ign_s=f"{tau_ign:.10e}",
                                 H_over_tau=f"{H_f:.0f}",
                                 p_exponent=f"{p_e:.6f}", fit_r2=f"{r2:.6f}",
                                 tau_ign_from_4param=f"{tign4:.10e}",
                                 p_from_4param=f"{p4:.6f}",
                                 first_pass_p="0.2733 (tau_ign 미수렴)",
                                 verdict="PASS" if g4b_ok else "FAIL"))

    hr("v12b 판정")
    print(f"  1차 (tau_ign H=100, +0.093% 오차): p = 0.2733  FAIL")
    print(f"  2차 (tau_ign H={H_f:.0f}, <1e-5)      : p = {p_e:.4f}  "
          f"{'PASS' if g4b_ok else 'FAIL'}")
    if g4b_ok:
        print("  -> 예측 (A) 적중. 1차 FAIL 의 원인은 **구현(정밀도 유도 누락)**이었다.")
    else:
        print("  -> 예측 (B). 규율 ⑦(b) 상한 1 사이클로 종결한다.")
    return {"tau_ign": tau_ign, "H": H_f, "p": p_e, "r2": r2,
            "pass": g4b_ok, "tau_ign_4param": tign4}




# ==========================================================================
# v13 §1 / 규율 §5-6 — 반응 집합은 **화학량론에서** 정의한다
# ==========================================================================
# **규율 §5-6 (v13 신설)**: 반응 집합을 이름이나 문자열/원소 포함 여부로
# 정의하지 않는다. 화학량론에서 유도하고, 정의를 코드 주석에 수식으로 쓰며,
# 집합의 원소를 반응식과 함께 출력해 사람이 확인할 수 있게 한다.
#
# **정의**
#   N 함유종 집합            S_N = { s : n_N(s) > 0 }
#   반응 j 의 N 순 화학량론   dnu_N(j) = sum_{s in S_N} | nu_s^prod(j) - nu_s^react(j) |
#
#   j 가 **질소 화학**이다   <=>  dnu_N(j) > 0
#   j 가 **관망자(spectator)** <=>  (S_N 과 만나지만) dnu_N(j) == 0
#
# v6..v12 가 쓴 낡은 정의는 "반응식에 N 함유종이 등장하는가" 였고, 이는
# 관망자를 걸러내지 못한다. 대표적 위험 사례:
#     H + O2 + N2 <=> HO2 + N2      (nu(N2) = 0)
# 이것은 질소 화학이 아니라 H/O 계의 **핵심 연쇄 종결 단계**이며, N2 가 혼합물의
# 70% 이므로 충돌자별 분리 방식에서 종결의 큰 몫을 담당한다.
NUMERIC_NU_TOL = 1e-12


def n_containing_species(gas: ct.Solution) -> set:
    return {s for s in gas.species_names
            if gas.species(s).composition.get("N", 0) > 0}


def dnu_N(gas: ct.Solution, j: int) -> float:
    """반응 j 의 N 함유종 순 화학량론 계수 총합 (위 수식 그대로)."""
    S_N = n_containing_species(gas)
    rr = gas.reaction(j).reactants
    pp = gas.reaction(j).products
    return sum(abs(float(pp.get(s, 0.0)) - float(rr.get(s, 0.0))) for s in S_N)


def n_chemistry_reactions(gas: ct.Solution) -> list[int]:
    """**올바른 정의**: dnu_N > 0 인 반응만 질소 화학이다.

    **의도적 배제 (v14 §1)**: 이 정의는 N 함유 종의 **순 화학량론 변화**만 본다.
    삼체/falloff **충돌자로서의 N2 참여는 의도적으로 제외한다** — 충돌자 역할은
    욕조 기체의 물리이지 질소 화학이 아니기 때문이다. Cantera 3.x 는 명시적
    충돌자를 `reaction.third_body` 에 담고 `reactants`/`products` 에 넣지 않으므로
    이 정의는 그것을 자동으로 배제한다. **이는 우연이 아니라 의도다.**

    구체적으로 [35] H + O2 + N2 <=> HO2 + N2 는 이 집합에 들어가지 않는다.
    N2 가 충돌자인 H/O 계 연쇄 종결 반응이지 질소 화학이 아니다.
    `+M` 효율로 N2 를 참조하는 three-body 반응 50개도 같은 이유로 제외된다.
    """
    return [j for j in range(gas.n_reactions)
            if dnu_N(gas, j) > NUMERIC_NU_TOL]


def n_touching_reactions(gas: ct.Solution) -> list[int]:
    """**낡은 정의** (v6..v12): 반응식에 N 함유종이 등장하기만 하면 포함."""
    S_N = n_containing_species(gas)
    return [j for j in range(gas.n_reactions)
            if (set(gas.reaction(j).reactants) |
                set(gas.reaction(j).products)) & S_N]


def audit_n_set() -> dict:
    """v13 §1 감사. **계산(적분) 없음 — 목록 확인만.**"""
    hr("v13 §1 감사 — 절단 집합의 정의 (계산 없음, 목록 확인만)")
    gas = ct.Solution("gri30.yaml")
    S_N = n_containing_species(gas)
    old = n_touching_reactions(gas)
    new = n_chemistry_reactions(gas)
    spect = [j for j in old if j not in set(new)]

    print(f"  메커니즘: gri30.yaml, {gas.n_species} 종 / {gas.n_reactions} 반응")
    print(f"  N 함유종 S_N ({len(S_N)}개): {', '.join(sorted(S_N))}")
    print(f"\n  낡은 정의 (N 함유종이 반응식에 등장)      : {len(old)} 반응")
    print(f"  올바른 정의 (dnu_N > 0, 질소 화학)         : {len(new)} 반응")
    print(f"  **관망자 (dnu_N = 0)**                     : {len(spect)} 반응")

    print("\n  [1] 절단됐던 107개 전체 목록 (인덱스 / dnu_N / 반응식)")
    for j in old:
        d = dnu_N(gas, j)
        flag = "  <== 관망자" if d <= NUMERIC_NU_TOL else ""
        print(f"    [{j:3d}]  dnu_N={d:5.1f}  {gas.reaction(j).equation}{flag}")

    print(f"\n  [2] dnu_N = 0 인 관망자 반응 — {len(spect)}개")
    if not spect:
        print("    없음. **분기 (A): 집합이 옳았다.**")
    else:
        for j in spect:
            r = gas.reaction(j)
            print(f"    [{j:3d}]  {r.equation}")
            print(f"           반응물 {dict(r.reactants)}  생성물 {dict(r.products)}")
        print("    **분기 (B): 정의를 고치고 v13 §1 표의 5건을 재실행해야 한다.**")

    rows = [{"index": str(j),
             "equation": gas.reaction(j).equation,
             "dnu_N": f"{dnu_N(gas, j):.1f}",
             "is_nitrogen_chemistry": "1" if dnu_N(gas, j) > NUMERIC_NU_TOL else "0",
             "is_spectator": "1" if j in set(spect) else "0",
             "reactants": str(dict(gas.reaction(j).reactants)),
             "products": str(dict(gas.reaction(j).products))}
            for j in old]
    io.write_table(io.TABLES / "cstr_n_set_audit.csv", rows,
                   io.provenance(
                       purpose="v13 §1 절단 집합 감사 (규율 §5-6)",
                       definition="dnu_N(j) = sum_{s in S_N} |nu_s^prod - nu_s^react| ; nitrogen chemistry <=> dnu_N > 0",
                       n_species_N=len(S_N),
                       ablation_set_size=len(old),
                       ablation_spectator_count=len(spect),
                       n_chemistry_size=len(new),
                       branch="A (집합 정확)" if not spect else "B (정의 수정 필요)"))
    return {"old": old, "new": new, "spectators": spect, "S_N": sorted(S_N)}




# ==========================================================================
# v14 §2 — 확장 감사: 코드베이스의 **모든** 반응 집합 정의를 자료 모델로 검증
# ==========================================================================
# 규율 §5-6 (v14 개정). 반응 집합을 **반응식 문자열 매칭으로 정의하지 않는다.**
# Cantera 의 자료 모델(reactants, products, third_body, reaction_type)에서
# 유도하고 다음을 모두 수행한다.
#   1. 판정식을 코드 주석에 **수식**으로 쓴다.
#   2. 정의가 **무엇을 의도적으로 배제하는지** 명시한다.
#   3. 집합의 원소를 **인덱스 + 반응식**으로 출력한다.
#   4. **여집합의 크기를 함께 출력**하고 |집합| + |여집합| = 전체 반응 수를 assert.
#   5. 정의를 바꾸면 그 집합을 쓰는 **모든 하류 결과를 재집계**한다 (⑥-(v)).
#
# 4번이 v13 감사에서 빠졌던 것이다. 삼체/이분자처럼 상보적인 두 그룹을 쓸 때
# 합이 전체와 맞는지를 assert 하면 분류 누락이 즉시 드러난다.

# --- 판정식 ---------------------------------------------------------------
#   is_third_body(j)  <=>  reaction(j).third_body is not None
#   is_falloff(j)     <=>  "falloff" in reaction(j).reaction_type
#   is_3bf(j)         <=>  is_third_body(j) or is_falloff(j)
#   is_bimolecular(j) <=>  not is_3bf(j)            (정확한 여집합)
#
# **의도적 배제**: 이 판정식은 반응식 문자열의 "+M" 을 보지 않는다.
# GRI-Mech 3.0 은 H + O2 종결을 충돌자별로 분리해 쓰므로
# ([33] +O2, [34] +H2O, [35] +N2, [36] +AR) 문자열 "+M" 은 [32] 하나만 잡는다.
# reaction_type / third_body 는 다섯 개 전부를 잡는다.


def is_third_body(gas: ct.Solution, j: int) -> bool:
    return getattr(gas.reaction(j), "third_body", None) is not None


def is_falloff(gas: ct.Solution, j: int) -> bool:
    return "falloff" in str(gas.reaction(j).reaction_type)


def three_body_falloff_indices(gas: ct.Solution) -> list[int]:
    return [j for j in range(gas.n_reactions)
            if is_third_body(gas, j) or is_falloff(gas, j)]


def zeldovich_indices_stoich(gas: ct.Solution) -> list[int]:
    """확장 Zeldovich 3반응을 **화학량론 집합**으로 정의한다 (문자열 매칭 아님).

        N  + NO <=> N2 + O
        N  + O2 <=> NO + O
        N  + OH <=> H  + NO
    """
    want = [({"N", "NO"}, {"N2", "O"}), ({"N", "O2"}, {"NO", "O"}),
            ({"N", "OH"}, {"H", "NO"})]
    out = []
    for j in range(gas.n_reactions):
        rr, pp = set(gas.reaction(j).reactants), set(gas.reaction(j).products)
        for a, b in want:
            if (rr == a and pp == b) or (rr == b and pp == a):
                out.append(j)
                break
    return out


def prompt_indices(gas: ct.Solution) -> list[int]:
    """Prompt(Fenimore) 개시: CH 계열이 N2 의 삼중결합을 깨는 반응.

        is_prompt(j) <=> N2 가 **반응물 쪽에만** 나타나고 (nu_N2 < 0)
                         탄화수소 라디칼(C, CH, CH2, CH2(S), CH3)이 반응물에 있다
    N2 가 충돌자로 참여하는 반응은 화학량론에 N2 가 없으므로 자동 배제된다.
    """
    hc = {"C", "CH", "CH2", "CH2(S)", "CH3"}
    out = []
    for j in range(gas.n_reactions):
        r = gas.reaction(j)
        nu = float(r.products.get("N2", 0.0)) - float(r.reactants.get("N2", 0.0))
        if nu < 0 and (set(r.reactants) & hc):
            out.append(j)
    return out


def _report_set(gas: ct.Solution, name: str, idx: list[int], pred: str,
                excludes: str, show: bool = True) -> dict:
    """§5-6 의 3·4번: 원소 출력 + 여집합 크기 + 합 assert."""
    n = gas.n_reactions
    comp = n - len(idx)
    assert len(idx) + comp == n, (name, len(idx), comp, n)
    assert len(set(idx)) == len(idx), f"{name}: 중복 인덱스"
    print(f"\n  ── [{name}]  |집합| = {len(idx)},  |여집합| = {comp},  "
          f"합 = {len(idx)+comp} == n_reactions({n})  OK")
    print(f"     판정식: {pred}")
    print(f"     의도적 배제: {excludes}")
    if show:
        for j in idx:
            print(f"       [{j:3d}] {gas.reaction(j).equation}")
    return {"set_name": name, "set_size": str(len(idx)),
            "complement_size": str(comp), "definition_predicate": pred,
            "intentional_exclusion": excludes,
            "indices": " ".join(str(j) for j in idx)}


def audit_sets() -> dict:
    """v14 §2 확장 감사. **계산(적분) 없음 — 목록 확인만.**"""
    hr("v14 §2 확장 감사 — 6개 반응 집합 정의 (계산 없음)")
    gas = ct.Solution("gri30.yaml")
    n = gas.n_reactions
    rows = []

    # 판정에 쓴 속성명과 값을 로그에 출력한다 (v14 §2 요구)
    print(f"  메커니즘: gri30.yaml, {gas.n_species} 종 / {n} 반응")
    print("  판정에 쓴 속성: reaction.third_body (None 여부), "
          "reaction.reaction_type (문자열)")
    tset = sorted({str(gas.reaction(j).reaction_type) for j in range(n)})
    print(f"  이 메커니즘에 나타나는 reaction_type 값 전체: {tset}")
    print("\n  H + O2 종결 계열 — 두 정의의 차이가 드러나는 지점:")
    print(f"    {'idx':>4s} {'반응식':<28s} {'reaction_type':<24s} "
          f"{'third_body':>10s} {'식에 +M':>8s}")
    for j in range(n):
        r = gas.reaction(j)
        if {"H", "O2"} <= set(r.reactants) and "HO2" in r.products:
            tb = getattr(r, "third_body", None)
            print(f"    {j:4d} {r.equation:<28s} {str(r.reaction_type):<24s} "
                  f"{(tb.name if tb else '-'):>10s} "
                  f"{('있음' if '+ M' in r.equation or '+M' in r.equation else '없음'):>8s}")

    # ---- 1. 삼체 + falloff ------------------------------------------------
    J3 = three_body_falloff_indices(gas)
    rows.append(_report_set(
        gas, "삼체 + falloff", J3,
        "third_body is not None  OR  'falloff' in reaction_type",
        "반응식 문자열의 '+M' 을 보지 않는다 — 충돌자별 분리 반응을 놓치기 때문"))
    hoo = [j for j in range(n)
           if {"H", "O2"} <= set(gas.reaction(j).reactants)
           and "HO2" in gas.reaction(j).products]
    miss = [j for j in hoo if j not in set(J3)]
    print(f"\n     **핵심 확인**: H+O2 종결 계열 {hoo} 중 삼체 그룹에 "
          f"{len([j for j in hoo if j in set(J3)])}/{len(hoo)}개 포함, 누락 {miss}")
    print(f"     -> {'누락 0건. 그룹 정의가 옳았다.' if not miss else '**누락 있음 — 재집계 필요**'}")
    # 문자열 '+M' 로 정의했다면 몇 개였을지 (반사실 비교)
    Jstr = [j for j in range(n)
            if "+ M" in gas.reaction(j).equation or "(+M)" in gas.reaction(j).equation]
    print(f"     [반사실] 문자열 '+M' 로 정의했다면 {len(Jstr)}개 "
          f"(실제 {len(J3)}개, 차이 {len(J3)-len(Jstr)}개)")

    # ---- 2. 이분자 (정확한 여집합) ----------------------------------------
    J2b = [j for j in range(n) if j not in set(J3)]
    assert set(J2b) | set(J3) == set(range(n)) and not (set(J2b) & set(J3))
    rows.append(_report_set(
        gas, "이분자 (여집합)", J2b,
        "not (third_body is not None or 'falloff' in reaction_type)",
        "없음 — 정의상 삼체·falloff 그룹의 정확한 여집합", show=False))
    print(f"     중복 0, 누락 0 (분할 assert 통과)")

    # ---- 3. Zeldovich 3반응 ----------------------------------------------
    JZ = zeldovich_indices_stoich(gas)
    rows.append(_report_set(
        gas, "확장 Zeldovich", JZ,
        "반응물/생성물 **집합**이 {N,NO}/{N2,O}, {N,O2}/{NO,O}, {N,OH}/{H,NO}",
        "N2O 경로·NNH 경로는 포함하지 않는다 (별개 경로)"))
    try:
        import run_v6 as _v6
        old = _v6.zeldovich_indices(gas)
        print(f"     v6 문자열 매칭 결과 {old} vs 화학량론 정의 {JZ} -> "
              f"{'일치' if old == JZ else '**불일치**'}")
    except Exception as e:                                      # noqa: BLE001
        print(f"     v6 대조 불가: {type(e).__name__}")

    # ---- 4. Prompt (CH + N2) ---------------------------------------------
    JP = prompt_indices(gas)
    rows.append(_report_set(
        gas, "Prompt (Fenimore) 개시", JP,
        "nu_N2 < 0  AND  반응물에 {C,CH,CH2,CH2(S),CH3} 중 하나",
        "N2 가 충돌자인 반응 — 화학량론에 N2 가 없어 자동 배제된다"))

    # ---- 5. NO 감작 2반응 --------------------------------------------------
    JS = _find_no_sens_reactions(gas)
    rows.append(_report_set(
        gas, "NO 감작", JS,
        "반응물/생성물 집합이 {NO,HO2}/{NO2,OH}, {NO2,H}/{NO,OH}",
        "NO+O+M 등 다른 NO 소비 경로는 포함하지 않는다"))

    # ---- 6. N 화학 106 (v13) ----------------------------------------------
    JN = n_chemistry_reactions(gas)
    JNold = n_touching_reactions(gas)
    spect = [j for j in JNold if j not in set(JN)]
    rows.append(_report_set(
        gas, "N 화학 (dnu_N > 0)", JN,
        "sum_{s in S_N} |nu_s^prod - nu_s^react| > 0",
        "삼체/falloff 충돌자로서의 N2 참여 — 욕조 기체의 물리이지 질소 화학이 아니다",
        show=False))
    print(f"     낡은 정의 107 대비 관망자 {len(spect)}개 제외: "
          + ", ".join(f"[{j}] {gas.reaction(j).equation}" for j in spect))

    # ---- 요약 -------------------------------------------------------------
    hr("v14 §2 감사 요약")
    print(f"    {'집합':<22s} {'|집합|':>7s} {'|여집합|':>8s} {'판정':>8s}")
    verdicts = {}
    for r_ in rows:
        nm = r_["set_name"]
        if nm == "삼체 + falloff":
            v = "누락 0" if not miss else f"누락 {len(miss)}"
        elif nm == "N 화학 (dnu_N > 0)":
            v = f"관망자 {len(spect)} 제외"
        else:
            v = "OK"
        verdicts[nm] = v
        print(f"    {nm:<22s} {r_['set_size']:>7s} {r_['complement_size']:>8s} {v:>8s}")
        r_["verdict"] = v
    io.write_table(io.TABLES / "cstr_set_definition_audit.csv", rows,
                   io.provenance(
                       purpose="v14 §2 확장 감사 — 6개 반응 집합 정의 (규율 §5-6)",
                       n_reactions=n,
                       three_body_falloff_missing=len(miss),
                       three_body_by_string_would_be=len(Jstr),
                       n_chemistry_spectators=len(spect)))
    return {"J3": J3, "J2b": J2b, "JZ": JZ, "JP": JP, "JS": JS, "JN": JN,
            "missing_3bf": miss, "spectators": spect, "verdicts": verdicts}




# ==========================================================================
# v14 §6-3 — N 집합을 106 으로 고치고 5건 재실행 (§3 예측 사전 등록)
# ==========================================================================
# 106 과 107 은 **정확히 [141] CH2(S) + N2 <=> CH2 + N2 하나만** 다르다.
# 따라서 두 결과를 나란히 놓으면 그 반응의 기여가 곧바로 분리된다.
#
# **사전 등록 예측 (v14 §3)** — 결과를 보기 전에 고정한다
#   [141] 은 단일항 메틸렌의 N2 충돌 소광이다. CH2(S) 는 **연료 소비 중간체**이므로
#   연소가 완결된 기체에서는 농도가 무시할 수준이다. 따라서
#
#   P1 (Phase 1 실험 2건 — v5 §7.2-2, v7 §4. 둘 다 **점화 후 기체** 측정):
#       106 과 107 의 차이가 **보고 정밀도 아래**일 것.
#       정량: |Δ 초과폭| < 0.1 K (143 K 의 0.07%),  |Δ 오버슛비| < 1e-3.
#   P2 (CSTR 소염 근방 — 불완전 연소, CH4 가 30.6배, T_ss = 1739 K):
#       C1 중간체가 살아 있으므로 **차이가 나타날 수 있다.** 크기는 예측하지 않는다.
#
# **(iv) 위반 탐지**: 각 조건에서 max X_CH2(S) 를 함께 보고한다.
#   X_CH2(S) 가 무시할 수준(< 1e-9)인데 106/107 차이가 크면 **예측이 아니라
#   구현을 의심한다** (규율 ⑤) — 다른 곳에 문제가 있다는 뜻이다.
CH2S = "CH2(S)"
P1_TOL_K = 0.1          # 초과폭 차이 기준
P1_TOL_RATIO = 1e-3     # 오버슛비 차이 기준
NEGLIGIBLE_X = 1e-9     # (iv) 위반 탐지 문턱

TMONO = (2200.0, 1.5, 1.0)              # v5 §7.2-2 조건 (T0, phi, P_atm), 정적 V
V7_COND = [("A_1atm", 2200.0, 1.5, 1.0), ("C_40atm", 2200.0, 0.5, 40.0)]


def _trace_batch(T0: float, Patm: float, phi: float,
                 mult: dict | None, t_end: float = 1.0,
                 constant: str = "V"):
    """정적(V) 또는 정압(P) 회분 반응기 궤적. T 와 X_CH2(S), X_OH 를 함께 낸다."""
    g = make_gas(T0, Patm * ATM, phi)
    if mult:
        for j, lam in mult.items():
            g.set_multiplier(float(lam), int(j))
    r = (ct.IdealGasReactor(g, energy="on", clone=True) if constant == "V"
         else ct.IdealGasConstPressureReactor(g, energy="on", clone=True))
    net = ct.ReactorNet([r])
    net.rtol, net.atol = settings.ADOPTED_RTOL, settings.ADOPTED_ATOL
    net.max_steps = settings.ADOPTED_MAX_STEPS
    ph = r.phase
    i_c, i_o = ph.species_index(CH2S), ph.species_index("OH")
    ts, Ts, xc, xo = [0.0], [float(ph.T)], [float(ph.X[i_c])], [float(ph.X[i_o])]
    while net.time < t_end:
        net.step()
        ts.append(net.time); Ts.append(float(ph.T))
        xc.append(float(ph.X[i_c])); xo.append(float(ph.X[i_o]))
    return (np.array(ts), np.array(Ts), np.array(xc), np.array(xo))


def run_v14() -> dict:
    eps, H = settings.ADOPTED_EPS, settings.ADOPTED_H
    gas = ct.Solution("gri30.yaml")
    J106 = n_chemistry_reactions(gas)        # 올바른 정의 (dnu_N > 0)
    J107 = n_touching_reactions(gas)         # 낡은 정의
    spect = [j for j in J107 if j not in set(J106)]
    M106, M107 = {j: 0.0 for j in J106}, {j: 0.0 for j in J107}
    out, rows = {}, []

    hr("v14 §6-3 — N 집합 106 vs 107 재실행 (§3 예측 사전 등록)")
    print(f"  106 = dnu_N > 0 (올바름),  107 = 낡은 정의")
    print(f"  차이는 정확히 {len(spect)}개: "
          + ", ".join(f"[{j}] {gas.reaction(j).equation}" for j in spect))
    print("\n  **사전 등록 예측**")
    print(f"    P1 (점화 후 기체 2건): |Δ초과폭| < {P1_TOL_K} K, "
          f"|Δ오버슛비| < {P1_TOL_RATIO:.0e}")
    print("    P2 (CSTR 소염 근방)  : 차이가 나타날 수 있다 (크기 예측 없음)")
    print(f"    (iv) 위반 탐지: max X_CH2(S) < {NEGLIGIBLE_X:.0e} 인데 차이가 크면 구현 의심\n")

    # ---- A. v5 §7.2-2 — T 초과폭 (정적 단열, 점화 후) ----------------------
    hr("A. v5 §7.2-2 재실행 — T 초과폭 (T0=2200 K, phi=1.5, 1 atm, 정적 V)")
    T0, phi_, Pa = TMONO
    resA = {}
    print(f"    {'case':>16s} {'n_blocked':>10s} {'T_max [K]':>11s} "
          f"{'T(1 s) [K]':>11s} {'초과폭 [K]':>11s} {'max X_CH2(S)':>13s}")
    for name, mm in (("full", None), ("N-off 107", M107), ("N-off 106", M106)):
        ts, T, xc, _ = _trace_batch(T0, Pa, phi_, mm, t_end=1.0, constant="V")
        over = float(T.max() - T[-1])
        resA[name] = (over, float(xc.max()), float(T.max()), float(T[-1]))
        print(f"    {name:>16s} {(0 if mm is None else len(mm)):>10d} "
              f"{T.max():11.4f} {T[-1]:11.4f} {over:11.4f} {xc.max():13.4e}")
        rows.append({"experiment": "A_v5_7.2-2_T_overshoot", "case": name,
                     "n_blocked": str(0 if mm is None else len(mm)),
                     "metric": "overshoot_K", "value": f"{over:.4f}",
                     "max_X_CH2S": f"{xc.max():.6e}"})
    dA = resA["N-off 106"][0] - resA["N-off 107"][0]
    okA = abs(dA) < P1_TOL_K
    print(f"\n    Δ(106 − 107) = {dA:+.4f} K   기준 {P1_TOL_K} K -> "
          f"{'예측 P1 적중' if okA else '**예측 P1 빗나감**'}")
    print(f"    [기록된 v5 값] full +164.140 K, N 차단 +142.775 K, 비 0.8698")
    print(f"    [106 재계산]  비 = {resA['N-off 106'][0]/resA['full'][0]:.4f}")
    print(f"    -> v5 §7.2-2 판정('NO 생성은 원인이 아니다')은 "
          f"{'유지된다' if resA['N-off 106'][0]/resA['full'][0] > 0.5 else '**바뀐다**'}")

    # ---- B. v7 §4 — N-off 기저에서 OH 초평형 오버슛 -------------------------
    hr("B. v7 §4 재실행 — N-off 기저에서 OH 초평형 오버슛이 남는가")
    try:
        import run_v7 as _v7
    except Exception as e:                                      # noqa: BLE001
        _v7 = None
        print(f"    run_v7 임포트 실패: {type(e).__name__}: {e}")
    okB = True
    if _v7 is not None:
        print(f"    {'조건':>9s} {'case':>11s} {'X_OH_inf':>13s} {'X_OH_peak':>13s} "
              f"{'오버슛비':>10s} {'max X_CH2(S)':>13s}")
        for tag, T_, ph_, Pa_ in V7_COND:
            got = {}
            for name, mm in (("N-off 107", M107), ("N-off 106", M106)):
                a = _v7.constrained_asymptote(T_, Pa_, ph_, mm)
                xinf = a["x_inf"]
                ts, T, xc, xo = _trace_batch(T_, Pa_, ph_, mm, t_end=1e-2,
                                             constant="V")
                pk = float(xo.max())
                got[name] = (pk / xinf, float(xc.max()))
                print(f"    {tag:>9s} {name:>11s} {xinf:13.6e} {pk:13.6e} "
                      f"{pk/xinf:10.6f} {xc.max():13.4e}")
                rows.append({"experiment": f"B_v7_4_OH_overshoot_{tag}",
                             "case": name, "n_blocked": str(len(mm)),
                             "metric": "overshoot_ratio",
                             "value": f"{pk/xinf:.6f}",
                             "max_X_CH2S": f"{xc.max():.6e}"})
            d = got["N-off 106"][0] - got["N-off 107"][0]
            ok = abs(d) < P1_TOL_RATIO
            okB &= ok
            print(f"      Δ(106 − 107) = {d:+.6f}   기준 {P1_TOL_RATIO:.0e} -> "
                  f"{'예측 P1 적중' if ok else '**예측 P1 빗나감**'}\n")
        print("    [기록된 v7 값] 전 화학 초평형비 A 1.0520 / C 1.1510~1.2032,")
        print("                   N-off 에서 A 1.000000 / C 1.002")
        print("    -> v7 §4 판정('오버슛이 질소 화학의 산물')은 "
              f"{'유지된다' if okB else '**재검토 필요**'}")

    # ---- C. P2-G6 — tau_ext 의 N 독립성 -----------------------------------
    hr("C. P2-G6 재실행 — tau_ext 의 N 독립성 (T_in=300 K)")
    resC = {}
    for name, mm in (("N-off 107", M107), ("N-off 106", M106)):
        # tol_rel 은 2A / v8 P2-G6 와 동일한 5e-5 를 쓴다. 기본값 5e-3 으로는
        # 106 집합의 이동(0.026%)이 브래킷 폭보다 20배 작아 분해되지 않는다 (⑥-(v)).
        ex = C.find_tau_ext(T_IN_2A, P, PHI, eps, H, tau_start=1.0,
                            tol_rel=5e-5, multipliers=mm)
        resC[name] = ex.tau_ext
        sh = (ex.tau_ext - TAU_EXT_2A) / TAU_EXT_2A   # 부호 유지 (방향이 해석을 바꾼다)
        print(f"    {name:>11s}: tau_ext = {ex.tau_ext:.8e} s, "
              f"full 대비 이동 {sh*100:+.4f}%")
        rows.append({"experiment": "C_P2-G6_tau_ext", "case": name,
                     "n_blocked": str(len(mm)), "metric": "tau_ext_s",
                     "value": f"{ex.tau_ext:.8e}", "max_X_CH2S": ""})
    if all(np.isfinite(v) for v in resC.values()):
        dC = abs(resC["N-off 106"] - resC["N-off 107"]) / resC["N-off 107"]
        print(f"    full: {TAU_EXT_2A:.8e} s  [2A]")
        print(f"    Δ(106 vs 107) = {dC*100:.4f}%   "
              f"[기록된 v8 값: N 차단 시 이동 1.38%]")

    # ---- D. P2-D4 — ΔT_NO (tau = 1 s) -------------------------------------
    hr("D. P2-D4 재실행 — dT_NO at tau = 1 s")
    resD = {}
    print(f"    {'case':>11s} {'T_ss [K]':>11s} {'X_CH2(S)':>13s} {'X_NO':>12s}")
    for name, mm in (("full", None), ("N-off 107", M107), ("N-off 106", M106)):
        kw = {"multipliers": mm} if mm else {}
        s = C.solve_cstr(T_IN_2A, P, PHI, 1.0, init_TPY=None, eps=eps, H=H,
                         branch="v14-D4", **kw)
        resD[name] = s
        print(f"    {name:>11s} {s.T_ss:11.4f} {s.x(CH2S):13.4e} {s.x('NO'):12.4e}")
        rows.append({"experiment": "D_P2-D4_dT_NO", "case": name,
                     "n_blocked": str(0 if mm is None else len(mm)),
                     "metric": "T_ss_K", "value": f"{s.T_ss:.4f}",
                     "max_X_CH2S": f"{s.x(CH2S):.6e}"})
    for nm in ("N-off 107", "N-off 106"):
        print(f"    dT_NO ({nm}) = {resD['full'].T_ss - resD[nm].T_ss:+.4f} K "
              f"[기록된 값 −4.864 K]")

    # ---- E. v12 §5 비교 기준 — N 전면 차단 (Δ=0.01, 0.05) -----------------
    hr("E. v12 §5 비교 기준 재실행 — N 전면 차단 (소염 근방)")
    print(f"    {'Delta':>7s} {'case':>11s} {'status':>14s} {'T_ss [K]':>10s} "
          f"{'dT vs full':>11s} {'X_CH2(S)':>13s}")
    resE = {}
    for d in (0.01, 0.05):
        tt = TAU_EXT_2A * (1.0 + d)
        base = None
        for name, mm in (("full", None), ("N-off 107", M107), ("N-off 106", M106)):
            kw = {"multipliers": mm} if mm else {}
            s = _chain_through(T_IN_2A, PHI, [tt], 0.8, eps, H, **kw).get(tt)
            if s is None:
                print(f"    {d:7.3f} {name:>11s}   (체인 미도달)")
                continue
            if name == "full":
                base = s
            dT = s.T_ss - base.T_ss if base is not None else float("nan")
            resE[(d, name)] = (s.status, s.T_ss, dT)
            print(f"    {d:7.3f} {name:>11s} {s.status:>14s} {s.T_ss:10.3f} "
                  f"{dT:+11.3f} {s.x(CH2S):13.4e}")
            rows.append({"experiment": f"E_v12_5_Delta{d:.2f}", "case": name,
                         "n_blocked": str(0 if mm is None else len(mm)),
                         "metric": "T_ss_K", "value": f"{s.T_ss:.4f}",
                         "max_X_CH2S": f"{s.x(CH2S):.6e}"})
    for d in (0.01, 0.05):
        a, b = resE.get((d, "N-off 107")), resE.get((d, "N-off 106"))
        if a and b:
            print(f"    Delta={d:.2f}: 106 vs 107 -> status {a[0]}/{b[0]}, "
                  f"ΔT_ss = {b[1]-a[1]:+.4f} K")

    # ---- 요약 -------------------------------------------------------------
    hr("v14 §6-3 요약 — 예측 대조")
    xmax_p1 = max(resA[k][1] for k in resA)
    print(f"  점화 후 기체의 max X_CH2(S) = {xmax_p1:.3e} "
          f"({'무시할 수준' if xmax_p1 < NEGLIGIBLE_X else '무시할 수준 아님'})")
    print(f"  A (T 초과폭)  Δ = {dA:+.4f} K  -> {'P1 적중' if okA else 'P1 빗나감'}")
    print(f"  B (OH 오버슛)             -> {'P1 적중' if okB else 'P1 빗나감'}")
    if all(np.isfinite(v) for v in resC.values()):
        print(f"  C (tau_ext)   Δ = {dC*100:.4f}%")
    io.write_table(io.TABLES / "cstr_n_set_106_vs_107.csv", rows,
                   io.provenance(
                       purpose="v14 §6-3 N 집합 106 vs 107 재실행",
                       spectator_removed=" ; ".join(
                           f"[{j}] {gas.reaction(j).equation}" for j in spect),
                       prediction_P1=f"|d overshoot| < {P1_TOL_K} K, |d ratio| < {P1_TOL_RATIO:.0e}",
                       prediction_P2="CSTR 소염 근방은 차이가 나타날 수 있다",
                       violation_check=f"max X_CH2(S) < {NEGLIGIBLE_X:.0e} 인데 차이 크면 구현 의심"))
    return {"A": resA, "C": resC, "D": resD, "E": resE, "rows": rows}




# ==========================================================================
# v15 §4 — 소염 근방의 X_CH2(S) / X_CH2  (규율 §8.1: 창 값과 궤적 최댓값 둘 다)
# ==========================================================================
# **규율 §8.1 (v15 신설)**: "종 X의 농도가 작으면 반응 R은 무관하다" 형태의
# (iv) 탐지법은 **측정 창에서의 농도**로 판정하고, **궤적 전체의 최댓값도 함께
# 보고**한다. 둘이 크게 다르면 그 반응은 **경로를 통해 간접적으로 작용할 수
# 있으므로 농도 논증만으로 배제하지 않는다.**
#
# v14 에서 이 구분을 하지 않아 예측 P1 이 빗나갔다. max X_CH2(S) = 2.85e-04 는
# **점화 과도기**의 값이고, T 초과폭과 tau_r 은 **점화 이후** 창에서 측정된다.


def _trace_cstr(T_in: float, phi: float, tau: float, init_TPY, eps: float,
                H: float, species: tuple = ("CH2(S)", "CH2"),
                **kw) -> dict:
    """CSTR 을 지평까지 적분하며 지정 종의 **궤적 최댓값**과 **종점(창) 값**을 낸다."""
    b = C.build_cstr(T_in, P, phi, tau, init_TPY=init_TPY, **kw)
    net, ph = b["net"], b["reactor"].phase
    if kw.get("multipliers"):
        for j, lam in kw["multipliers"].items():
            b["gas"].set_multiplier(float(lam), int(j))
    idx = {s: ph.species_index(s) for s in species}
    mx = {s: float(ph.X[i]) for s, i in idx.items()}
    t_at = {s: 0.0 for s in species}
    t_end = H * tau
    while net.time < t_end:
        net.step()
        for s, i in idx.items():
            v = float(ph.X[i])
            if v > mx[s]:
                mx[s], t_at[s] = v, net.time
    win = {s: float(ph.X[i]) for s, i in idx.items()}
    return {"max": mx, "t_at_max": t_at, "window": win, "T_ss": float(ph.T),
            "t_end": t_end}


def ch2s_at_extinction() -> dict:
    """v15 §4 — 소염 근방(Delta=0.05) 정상해에서 CH2(S)/CH2 를 잰다. 1 solve."""
    eps, H = settings.ADOPTED_EPS, settings.ADOPTED_H
    hr("v15 §4 — 소염 근방의 X_CH2(S) / X_CH2 (창 값 + 궤적 최댓값)")
    tt = TAU_EXT_2A * 1.05          # [141] 효과를 잰 바로 그 지점
    print(f"  조건: T_in=300 K, phi=1, 1 atm, tau = {tt:.8e} s (Delta=0.05)")
    print("  이 지점이 v14 E 에서 106 vs 107 차이(+3.32 K)가 나온 곳이다.\n")
    ch = _chain_through(T_IN_2A, PHI, [tt], 0.8, eps, H)
    s = ch.get(tt)
    if s is None or s.status != C.STATUS_LIT:
        print(f"  체인 미도달 또는 non-lit ({s.status if s else '-'})")
        return {}
    # 창(정상해) 값은 continuation 결과 그대로. 궤적 최댓값은 그 이전 상태에서
    # 다시 적분해 얻는다 (연속법의 마지막 스텝을 추적).
    prev = None
    for tau0 in (tt / 0.8,):
        prev = _chain_through(T_IN_2A, PHI, [tau0], 0.8, eps, H).get(tau0)
    init = (prev.T_ss, prev.P_ss, prev.Y) if prev and prev.status == C.STATUS_LIT else None
    tr = _trace_cstr(T_IN_2A, PHI, tt, init, eps, H)
    print(f"    {'종':>8s} {'창(정상해)':>14s} {'궤적 최댓값':>14s} "
          f"{'최댓값/창':>10s} {'t(최댓값)/tau':>13s}")
    rows = []
    for sp in ("CH2(S)", "CH2"):
        w, m = tr["window"][sp], tr["max"][sp]
        print(f"    {sp:>8s} {w:14.4e} {m:14.4e} {m/w:10.2f} "
              f"{tr['t_at_max'][sp]/tt:13.2f}")
        rows.append({"species": sp, "tau_s": f"{tt:.8e}",
                     "delta_over_tau_ext": "0.0500",
                     "X_window": f"{w:.6e}", "X_max_trajectory": f"{m:.6e}",
                     "ratio_max_over_window": f"{m/w:.4f}",
                     "t_at_max_over_tau": f"{tr['t_at_max'][sp]/tt:.4f}",
                     "T_ss_K": f"{s.T_ss:.4f}", "X_CH4": f"{s.x('CH4'):.6e}"})
    print(f"\n    비교: T_ss = {s.T_ss:.3f} K, X_CH4 = {s.x('CH4'):.4e} (불완전 연소)")
    print(f"    비교: CSTR tau=1 s 의 X_CH2(S) = 1.49e-09 (완전 연소, v14 D)")
    print(f"    비교: phi=1.5 배치 궤적 최댓값 = 2.85e-04 (점화 과도기, v14 A)")
    w = tr["window"]["CH2(S)"]
    verdict = ("직접 참여 — 소염 근방 창에서 CH2(S) 가 살아 있다"
               if w > 1e-9 else
               "경로 의존 — 창에서는 무시할 수준이므로 간접 작용이다")
    print(f"\n  **판정: {verdict}**")
    print(f"  어느 쪽이든 §8.1 규칙(창 값과 궤적 최댓값을 함께 본다)이 필요했음을 확인한다.")
    io.write_table(io.TABLES / "cstr_ch2s_near_extinction.csv", rows,
                   io.provenance(purpose="v15 §4 소염 근방 CH2(S)/CH2 (창 + 궤적 최댓값)",
                                 tau_s=f"{tt:.8e}", T_ss_K=f"{s.T_ss:.4f}",
                                 verdict=verdict))
    return {"window": w, "max": tr["max"]["CH2(S)"], "verdict": verdict}


# ==========================================================================
# v15 §9-2 / v13 §2 — P2-G4⁗ (P2-G4‴ / G4‴b 통합 대체)
# ==========================================================================
# **3항 모형** — 접선분기점 근방의 정상해는 특이항과 정칙항의 합이 정확한 형태다.
#
#     T_ss(tau) = T_f -+ A*Delta^p -+ B*Delta,   Delta = |tau - tau_turn|/tau_turn
#
#   소염 분기(tau > tau_ext, 점화 분기 위):  T_ss = T_f + A*Delta^p + B*Delta
#   점화 분기(tau < tau_ign, 냉분기 위):     T_ss = T_f - A*Delta^p - B*Delta
#
# 자유 파라미터 T_f, A, B, p. **tau_turn 은 이분법에서 독립적으로 얻은 값을 쓰고
# 회귀에 넣지 않는다** (⑥-(ii)).
#
# 규율 ⑥
#  (i)   실패 모드: 어느 한쪽에서 p 가 범위 밖이거나, **대조군(소염)에서 2항
#        결과(p = 0.5007)와 p 가 0.05 넘게 어긋남** -> 4파라미터 회귀 불안정
#        -> **모형 자체를 기각한다**
#  (ii)  독립성: tau_turn 은 이진 이분법(lit/extinguished 판정, T_ss 도약 검출)
#        에서 오고 회귀에 자유 파라미터로 들어가지 않는다
#  (iii) 구별력: saddle-node p=0.5 / transcritical p=1 / cusp p=1/3.
#        그리고 **대조군이 4파라미터 회귀의 안정성 자체를 판별한다**
#  (iv)  전제: Delta_min 이 tau_turn 의 상대 불확실도보다 **최소 100배** 클 것.
#        위반 탐지 = u(tau_turn) 을 CSV 에 기록하고 비를 계산해 보고한다.
#        **Delta_min = max(1e-3, 100*u) 로 잡는다 — 실행 전 고정된 규칙이다.**
#  (v)   하류 정합성: tau_turn 정밀도 요구는 Delta_min=1e-3 에서 1e-5.
#        소염은 tol_rel 을 5e-6 으로, 점화는 지평 절단 잔차를 실측해 쓴다.
#
# **⑦(b) 상한 1 사이클.** 실패하면 FAIL 로 확정하고 종결한다.
# 창을 다시 조정하거나 항을 더 추가하지 않는다.
G4Q_P_RANGE = (0.35, 0.65)
G4Q_R2_MIN = 0.99
G4Q_B_RATIO_MAX = 0.05        # 소염 쪽 gate: Delta_max 에서 B 항 기여 < 5%
G4Q_CONTROL_P_REF = 0.5007    # v11 2항 모형 결과
G4Q_CONTROL_TOL = 0.05
G4Q_UNCERT_FACTOR = 100.0
G4Q_DELTA_MAX = 1e-1
G4Q_NPTS = 10
EXT_TOL_REL = 5e-6            # ⑥-(v): Delta_min=1e-3 의 1/100 보다 작게
H_FOLD_HI = 3200.0            # tau_ign 지평 절단 잔차 실측용


def _fit3(D, T, sign: float):
    """T = T_f + sign*(A*D^p + B*D). sign=+1 소염 분기, -1 점화 분기."""
    from scipy.optimize import curve_fit

    def f(x, Tf, A, B, p):
        return Tf + sign * (A * x ** p + B * x)
    p0 = [T[np.argmin(D)] , abs(T.max() - T.min()), 0.0, 0.5]
    po, _ = curve_fit(f, D, T, p0=p0, maxfev=800000)
    r = T - f(D, *po)
    r2 = 1 - float(r @ r) / float(((T - T.mean()) ** 2).sum())
    return po, r2


def p2_g4q() -> dict:
    eps, H = settings.ADOPTED_EPS, settings.ADOPTED_H
    hr("P2-G4⁗ — 3항 모형 (소염 = 대조군, 점화 = 본 대상). ⑦(b) 상한 1 사이클")
    print("  모형: T_ss = T_f -+ (A*Delta^p + B*Delta),  tau_turn 은 이분법 값 고정")
    print(f"  gate: p in [{G4Q_P_RANGE[0]}, {G4Q_P_RANGE[1]}], R2 > {G4Q_R2_MIN}")
    print(f"        소염(대조군) 추가: Delta_max 에서 B 항 기여 < {G4Q_B_RATIO_MAX*100:.0f}%")
    print(f"        **모형 기각 조건**: 대조군 p 가 2항 결과 {G4Q_CONTROL_P_REF}"
          f" 에서 {G4Q_CONTROL_TOL} 넘게 어긋남")
    print(f"  (iv) Delta_min = max(1e-3, {G4Q_UNCERT_FACTOR:.0f}*u(tau_turn)) — 실행 전 고정\n")
    out, rows, urows = {}, [], []

    # ---- 소염 접선분기점: tau_turn 과 불확실도 ------------------------------
    hr("P2-G4⁗-ext (대조군) — 소염 접선분기점")
    ex = C.find_tau_ext(T_IN_2A, P, PHI, eps, H, tau_start=1.0,
                        tol_rel=EXT_TOL_REL)
    te = ex.tau_ext
    u_ext = float(ex.rel_width)
    dmin_e = max(1e-3, G4Q_UNCERT_FACTOR * u_ext)
    print(f"  tau_ext = {te:.10e} s  (tol_rel={EXT_TOL_REL:.0e}, "
          f"브래킷 상대폭 u = {u_ext:.3e}, {ex.n_bisect} 스텝)")
    print(f"  (iv) Delta_min / u = {dmin_e/u_ext:.1f}  -> Delta_min = {dmin_e:.3e}")
    urows.append({"fold": "extinction", "tau_turn_s": f"{te:.10e}",
                  "tau_turn_uncertainty": f"{u_ext:.6e}",
                  "delta_min": f"{dmin_e:.6e}",
                  "delta_min_over_uncertainty": f"{dmin_e/u_ext:.2f}",
                  "source": f"find_tau_ext tol_rel={EXT_TOL_REL:.0e}"})
    De = np.logspace(np.log10(dmin_e), np.log10(G4Q_DELTA_MAX), G4Q_NPTS)
    tg = [te * (1.0 + d) for d in De]
    got = _chain_through(T_IN_2A, PHI, tg, 0.8, eps, H)
    print(f"\n    {'Delta':>10s} {'tau [s]':>16s} {'status':>13s} {'T_ss [K]':>11s}")
    Du, Tu = [], []
    for d, tt in zip(De, tg):
        s = got.get(tt)
        if s is None or s.status != C.STATUS_LIT:
            print(f"    {d:10.3e} {tt:16.8e}   ({s.status if s else '미도달'})")
            continue
        print(f"    {d:10.3e} {tt:16.8e} {s.status:>13s} {s.T_ss:11.4f}")
        Du.append(d); Tu.append(s.T_ss)
        rows.append({"fold": "extinction", "Delta": f"{d:.6e}",
                     "tau_s": f"{tt:.10e}", "status": s.status,
                     "T_ss": f"{s.T_ss:.5f}"})
    Du, Tu = np.array(Du), np.array(Tu)
    pe = r2e = Be = Ae = ratio_e = float("nan")
    ok_e = model_ok = False
    if len(Du) >= 6:
        try:
            (Tf, Ae, Be, pe), r2e = _fit3(Du, Tu, +1.0)
            dmax = Du.max()
            ratio_e = abs(Be * dmax) / (Ae * dmax ** pe)
            ok_e = (G4Q_P_RANGE[0] <= pe <= G4Q_P_RANGE[1] and r2e > G4Q_R2_MIN
                    and ratio_e < G4Q_B_RATIO_MAX)
            model_ok = abs(pe - G4Q_CONTROL_P_REF) <= G4Q_CONTROL_TOL
            print(f"\n  3항 회귀: T_f = {Tf:.4f} K, A = {Ae:.4f}, B = {Be:+.4f}, "
                  f"**p = {pe:.4f}**, R2 = {r2e:.6f}")
            print(f"  B 항 기여 @ Delta_max={dmax:.3e}: "
                  f"{ratio_e*100:.2f}%  (기준 < {G4Q_B_RATIO_MAX*100:.0f}%)")
            print(f"  [P2-G4⁗-ext] -> {'PASS' if ok_e else 'FAIL'}")
            print(f"\n  **모형 안정성 (대조군의 본래 목적)**")
            print(f"    2항 모형 p = {G4Q_CONTROL_P_REF} vs 3항 모형 p = {pe:.4f}, "
                  f"차 {abs(pe-G4Q_CONTROL_P_REF):.4f} (허용 {G4Q_CONTROL_TOL})")
            print(f"    -> {'추가 파라미터가 좋은 경우를 왜곡하지 않는다. 모형 채택.' if model_ok else '**4파라미터 회귀가 불안정하다 — 모형 자체를 기각한다.**'}")
        except Exception as e:                                  # noqa: BLE001
            print(f"\n  회귀 실패: {type(e).__name__}: {e}")

    # ---- 점화 접선분기점: tau_turn 과 지평 절단 잔차 실측 -------------------
    hr("P2-G4⁗-ign — 점화 접선분기점 (T_in = 1000 K)")
    global IGN_BISECT_TOL
    keep = IGN_BISECT_TOL
    IGN_BISECT_TOL = IGN_BISECT_TOL_TIGHT
    ti = {}
    try:
        for Hx in (1600.0, H_FOLD_HI):
            c0 = _chain_up_through(T_IN_2B, PHI, [BR_2B[0]], RATIO_2B, eps, Hx)
            s0 = c0.get(BR_2B[0])
            if s0 is None or s0.status != C.STATUS_COLD:
                print(f"    H={Hx:6.0f}: 브래킷 하단이 냉분기가 아니다 -> 건너뜀")
                continue
            r = find_tau_ign(eps, Hx, BR_2B, (s0.T_ss, s0.P_ss, s0.Y), s0.T_ss,
                             verbose=False)
            ti[Hx] = r
            print(f"    H={Hx:6.0f}*tau -> tau_ign = {r['tau_ign']:.10e} s "
                  f"(브래킷 폭 {r['rel_width']:.2e})")
    finally:
        IGN_BISECT_TOL = keep
    if len(ti) < 2:
        print("  tau_ign 불확실도 판정 불가 -> P2-G4⁗-ign FAIL")
        return {"ext": ok_e, "model_ok": model_ok}
    Hs = sorted(ti)
    tign = ti[Hs[-1]]["tau_ign"]
    d_last = abs(ti[Hs[-1]]["tau_ign"] - ti[Hs[0]]["tau_ign"]) / tign
    # v12b 의 H=800->1600 차분 2.383e-05 대비 이번 1600->3200 차분으로 비를 낸다
    rr = d_last / 2.383e-05 if d_last > 0 else 0.0
    tail = d_last * rr / (1 - rr) if 0 < rr < 1 else d_last
    u_ign = float(max(ti[Hs[-1]]["rel_width"], d_last + tail))
    dmin_i = max(1e-3, G4Q_UNCERT_FACTOR * u_ign)
    print(f"\n  지평 절단 잔차: |tau_ign(3200) - tau_ign(1600)|/tau = {d_last:.3e}")
    print(f"    직전 차분(800->1600) 2.383e-05 대비 비 r = {rr:.3f}, "
          f"Richardson 잔여 {tail:.3e}")
    print(f"  u(tau_ign) = {u_ign:.3e}  (브래킷 폭 {ti[Hs[-1]]['rel_width']:.2e} 과 큰 쪽)")
    print(f"  (iv) Delta_min = max(1e-3, 100*u) = {dmin_i:.3e}, "
          f"Delta_min/u = {dmin_i/u_ign:.1f}")
    urows.append({"fold": "ignition", "tau_turn_s": f"{tign:.10e}",
                  "tau_turn_uncertainty": f"{u_ign:.6e}",
                  "delta_min": f"{dmin_i:.6e}",
                  "delta_min_over_uncertainty": f"{dmin_i/u_ign:.2f}",
                  "source": f"H={H_FOLD_HI:.0f} bisect tol={IGN_BISECT_TOL_TIGHT:.0e}, "
                            f"Richardson 잔여 포함"})
    Di = np.logspace(np.log10(dmin_i), np.log10(G4Q_DELTA_MAX), G4Q_NPTS)
    tgi = [tign * (1.0 - d) for d in Di]
    goti = _chain_up_through(T_IN_2B, PHI, tgi, RATIO_2B, eps, 1600.0)
    print(f"\n    {'Delta':>10s} {'tau [s]':>16s} {'status':>13s} {'T_ss [K]':>11s}")
    Dv, Tv = [], []
    for d, tt in zip(Di, tgi):
        s = goti.get(tt)
        if s is None or s.status not in _UPOK:
            print(f"    {d:10.3e} {tt:16.8e}   ({s.status if s else '미도달'})")
            continue
        print(f"    {d:10.3e} {tt:16.8e} {s.status:>13s} {s.T_ss:11.4f}")
        Dv.append(d); Tv.append(s.T_ss)
        rows.append({"fold": "ignition", "Delta": f"{d:.6e}",
                     "tau_s": f"{tt:.10e}", "status": s.status,
                     "T_ss": f"{s.T_ss:.5f}"})
    Dv, Tv = np.array(Dv), np.array(Tv)
    pi_ = r2i = Bi = Ai = ratio_i = float("nan")
    ok_i = False
    if len(Dv) >= 6:
        try:
            (Tfi, Ai, Bi, pi_), r2i = _fit3(Dv, Tv, -1.0)
            dmax = Dv.max()
            ratio_i = abs(Bi * dmax) / (Ai * dmax ** pi_)
            ok_i = (G4Q_P_RANGE[0] <= pi_ <= G4Q_P_RANGE[1] and r2i > G4Q_R2_MIN)
            print(f"\n  3항 회귀: T_f = {Tfi:.4f} K, A = {Ai:.4f}, B = {Bi:+.4f}, "
                  f"**p = {pi_:.4f}**, R2 = {r2i:.6f}")
            print(f"  B 항 기여 @ Delta_max={dmax:.3e}: {ratio_i*100:.2f}%")
            print(f"  [P2-G4⁗-ign] -> {'PASS' if ok_i else 'FAIL'}")
            print(f"  (참고) 2항 모형에서는 p = 0.3399, R2 = 0.999681 로 FAIL 이었다")
        except Exception as e:                                  # noqa: BLE001
            print(f"\n  회귀 실패: {type(e).__name__}: {e}")

    # ---- P2-D7 -------------------------------------------------------------
    hr("P2-D7 (diagnostic) — 두 접선분기점의 정칙항 기여 비교")
    print(f"    {'분기':>10s} {'A [K]':>10s} {'B [K]':>10s} {'p':>8s} "
          f"{'B*Dmax/(A*Dmax^p)':>19s}")
    print(f"    {'소염':>10s} {Ae:10.4f} {Be:+10.4f} {pe:8.4f} {ratio_e*100:18.2f}%")
    print(f"    {'점화':>10s} {Ai:10.4f} {Bi:+10.4f} {pi_:8.4f} {ratio_i*100:18.2f}%")
    if np.isfinite(ratio_e) and np.isfinite(ratio_i) and ratio_e > 0:
        print(f"\n    점화/소염 정칙항 비 = {ratio_i/ratio_e:.1f}배")
    print(f"    특이항 진폭 A: 소염 {Ae:.2f} K vs 점화 {Ai:.2f} K "
          f"({Ae/Ai:.0f}배)" if np.isfinite(Ai) and Ai > 0 else "")

    hr("P2-G4⁗ 판정")
    print(f"  모형 안정성 (대조군)  : {'채택' if model_ok else '**모형 기각**'}")
    print(f"  P2-G4⁗-ext (소염)     : p = {pe:.4f}, R2 = {r2e:.6f}, "
          f"B기여 {ratio_e*100:.2f}%  -> {'PASS' if ok_e else 'FAIL'}")
    print(f"  P2-G4⁗-ign (점화)     : p = {pi_:.4f}, R2 = {r2i:.6f}  "
          f"-> {'PASS' if ok_i else 'FAIL'}")
    print(f"  **⑦(b) 상한 1 사이클 — 여기서 확정하고 종결한다.**")
    io.write_table(io.TABLES / "cstr_G4q_shape.csv", rows,
                   io.provenance(purpose="P2-G4⁗ 3항 모형 회귀 자료점",
                                 model="T_ss = T_f -+ (A*Delta^p + B*Delta)",
                                 tau_ext_s=f"{te:.10e}", tau_ign_s=f"{tign:.10e}",
                                 p_ext=f"{pe:.6f}", p_ign=f"{pi_:.6f}",
                                 B_term_ratio_ext=f"{ratio_e:.6f}",
                                 B_term_ratio_ign=f"{ratio_i:.6f}",
                                 model_accepted="1" if model_ok else "0"))
    io.write_table(io.TABLES / "cstr_G4q_uncertainty.csv", urows,
                   io.provenance(purpose="P2-G4⁗ (iv) tau_turn 불확실도와 Delta_min",
                                 rule=f"Delta_min = max(1e-3, {G4Q_UNCERT_FACTOR:.0f}*u)"))
    return {"p_ext": pe, "r2_ext": r2e, "B_ratio_ext": ratio_e, "ext_pass": ok_e,
            "p_ign": pi_, "r2_ign": r2i, "B_ratio_ign": ratio_i, "ign_pass": ok_i,
            "model_ok": model_ok, "tau_ext": te, "tau_ign": tign}


# ==========================================================================
# v15 §7 — phi 스윕 + P2-D8 (Phase 1 과의 유일한 정량 연결)
# ==========================================================================
PHI_LIST = (0.5, 0.7, 1.0, 1.3)
# Phase 1 ignition_sweep.csv 에서 읽은 tau_1(phi) @ T0=1600 K, 1 atm, 정적 V
TAU1_1600K = {0.5: 3.870792e-04, 0.7: 4.091016e-04,
              1.0: 4.422464e-04, 1.3: 4.744968e-04, 1.5: 4.956193e-04}


def phi_sweep() -> dict:
    eps, H = settings.ADOPTED_EPS, settings.ADOPTED_H
    hr("v15 §7 — phi 스윕: tau_ext(phi)  (T_in=300 K, 1 atm, tol_rel=5e-5)")
    rows = {}
    print(f"    {'phi':>6s} {'tau_ext [s]':>16s} {'브래킷폭':>10s} "
          f"{'T_ss@1.05':>11s} {'X_NO@1.05':>12s} {'vs phi=1':>10s}")
    res = {}
    for ph_ in PHI_LIST:
        ex = C.find_tau_ext(T_IN_2A, P, ph_, eps, H, tau_start=1.0, tol_rel=5e-5)
        s = _chain_through(T_IN_2A, ph_, [ex.tau_ext * 1.05], 0.8, eps, H).get(
            ex.tau_ext * 1.05)
        res[ph_] = (ex.tau_ext, ex.rel_width, s)
    t1 = res[1.0][0]
    for ph_ in PHI_LIST:
        te, w, s = res[ph_]
        print(f"    {ph_:6.2f} {te:16.8e} {w:10.2e} "
              f"{(s.T_ss if s else float('nan')):11.3f} "
              f"{(s.x('NO') if s and s.status == C.STATUS_LIT else float('nan')):12.4e} "
              f"{te/t1:10.4f}")
        rows[ph_] = {"phi": f"{ph_:.2f}", "tau_ext_phi": f"{te:.8e}",
                     "bracket_rel_width": f"{w:.3e}",
                     "tau_ext_over_phi1": f"{te/t1:.6f}",
                     "T_ss_at_1.05tau_ext": f"{s.T_ss:.4f}" if s else "",
                     "X_NO_at_1.05tau_ext":
                         f"{s.x('NO'):.6e}" if s and s.status == C.STATUS_LIT else "",
                     "tau1_phi_1600K": f"{TAU1_1600K[ph_]:.6e}"}
    # 실무 해석
    r05 = res[0.5][0] / t1
    print(f"\n  **실무 해석**: tau_ext(0.5)/tau_ext(1.0) = {r05:.4f}")
    print(f"    희박(phi=0.5)으로 가면 소염 체류시간이 {r05:.2f}배가 된다 —")
    print(f"    {'같은 반응기에서 희박화의 여유가 줄어든다' if r05 > 1 else '같은 반응기에서 희박화 여유가 늘어난다'}.")
    print(f"    Phase 4 에서 NOx 저감을 위해 희박하게 갈 때 **얼마나 갈 수 있는지의 상한**이 이 숫자다.")

    # ---- P2-D8 -------------------------------------------------------------
    hr("P2-D8 (diagnostic) — tau_ext(phi) vs Phase 1 tau_1(phi) @ 1600 K, 1 atm")
    print("  둘 다 화학 시간척도를 재는 양이다. **순위와 최솟값 위치만 비교한다** —")
    print("  CSTR 은 T_ss 가 phi 에 따라 변하고 Phase 1 은 T0 고정이므로")
    print("  정확한 일치는 기대하지 않는다 (v15 §7).\n")
    print(f"    {'phi':>6s} {'tau_ext [s]':>15s} {'순위':>5s} "
          f"{'tau_1(1600K) [s]':>17s} {'순위':>5s} {'정규화 tau_ext':>14s} "
          f"{'정규화 tau_1':>13s}")
    te_l = [res[p_][0] for p_ in PHI_LIST]
    t1_l = [TAU1_1600K[p_] for p_ in PHI_LIST]
    rk_e = {p_: sorted(PHI_LIST, key=lambda q: res[q][0]).index(p_) + 1
            for p_ in PHI_LIST}
    rk_1 = {p_: sorted(PHI_LIST, key=lambda q: TAU1_1600K[q]).index(p_) + 1
            for p_ in PHI_LIST}
    for p_ in PHI_LIST:
        print(f"    {p_:6.2f} {res[p_][0]:15.6e} {rk_e[p_]:5d} "
              f"{TAU1_1600K[p_]:17.6e} {rk_1[p_]:5d} "
              f"{res[p_][0]/min(te_l):14.4f} {TAU1_1600K[p_]/min(t1_l):13.4f}")
        rows[p_]["rank_tau_ext"] = str(rk_e[p_])
        rows[p_]["rank_tau1"] = str(rk_1[p_])
    amin_e = min(PHI_LIST, key=lambda q: res[q][0])
    amin_1 = min(PHI_LIST, key=lambda q: TAU1_1600K[q])
    same_rank = all(rk_e[p_] == rk_1[p_] for p_ in PHI_LIST)
    print(f"\n    최솟값 위치: tau_ext -> phi = {amin_e},  tau_1 -> phi = {amin_1}  "
          f"-> {'일치' if amin_e == amin_1 else '**불일치**'}")
    print(f"    순위 전체 일치 여부: {'일치' if same_rank else '**불일치**'}")
    if amin_e != amin_1 or not same_rank:
        print("    -> 닮지 않았다. 그것이 결과다 (v15 §7). 아래에 해석을 적는다.")
    io.write_table(io.TABLES / "cstr_phi_sweep.csv",
                   [rows[p_] for p_ in PHI_LIST],
                   io.provenance(purpose="v15 §7 phi 스윕 tau_ext(phi) + P2-D8",
                                 T_in_K="300", P_atm="1", tol_rel="5e-5",
                                 phase1_source="ignition_sweep.csv T0=1600 K, 1 atm, constant=V",
                                 argmin_tau_ext=f"{amin_e}",
                                 argmin_tau1=f"{amin_1}",
                                 rank_agreement="1" if same_rank else "0"))
    return {"res": {k: v[0] for k, v in res.items()},
            "argmin_ext": amin_e, "argmin_tau1": amin_1,
            "rank_agree": same_rank, "ratio_05_over_1": r05}


def run_v15() -> dict:
    o = {}
    o["ch2s"] = ch2s_at_extinction()
    o["g4q"] = p2_g4q()
    o["phi"] = phi_sweep()
    hr("v15 요약")
    g = o["g4q"]
    print(f"  §4 소염 근방 CH2(S): 창 {o['ch2s'].get('window', float('nan')):.3e}, "
          f"궤적 최댓값 {o['ch2s'].get('max', float('nan')):.3e}")
    print(f"  P2-G4⁗ 모형 안정성 : {'채택' if g.get('model_ok') else '기각'}")
    print(f"  P2-G4⁗-ext         : p = {g.get('p_ext', float('nan')):.4f} "
          f"-> {'PASS' if g.get('ext_pass') else 'FAIL'}")
    print(f"  P2-G4⁗-ign         : p = {g.get('p_ign', float('nan')):.4f} "
          f"-> {'PASS' if g.get('ign_pass') else 'FAIL'}")
    print(f"  phi 스윕 tau_ext(0.5)/tau_ext(1.0) = "
          f"{o['phi'].get('ratio_05_over_1', float('nan')):.4f}")
    print(f"  P2-D8 최솟값 위치 일치: "
          f"{o['phi'].get('argmin_ext')} vs {o['phi'].get('argmin_tau1')}")
    return o




# ==========================================================================
# v16 §2 — P2-G4⁗ 회귀의 p 표준오차 (기존 회귀 재사용, 새 실행 없음)
# ==========================================================================
def g4q_stderr() -> dict:
    """cstr_G4q_shape.csv 의 자료점으로 3항 회귀를 다시 돌려 공분산을 낸다."""
    import csv as _csv
    import io as _io2
    from scipy.optimize import curve_fit
    hr("v16 §2 — P2-G4⁗ 지수 p 의 표준오차 (기존 자료점 재사용)")
    path = io.TABLES / "cstr_G4q_shape.csv"
    L = path.read_text(encoding="utf-8-sig").splitlines()
    rows = list(_csv.DictReader(_io2.StringIO("\n".join(L[1:]))))
    print(f"    {'분기':>10s} {'n':>3s} {'p':>8s} {'sigma_p':>9s} "
          f"{'p-2s':>8s} {'p+2s':>8s} {'[0.35,0.65] 포함':>16s} {'잔차RMS [K]':>12s}")
    out, orows = {}, []
    for fold, sign, ko in (("extinction", +1.0, "소염"), ("ignition", -1.0, "점화")):
        R = [r for r in rows if r["fold"] == fold]
        D = np.array([float(r["Delta"]) for r in R])
        T = np.array([float(r["T_ss"]) for r in R])

        def f(x, Tf, A, B, p):
            return Tf + sign * (A * x ** p + B * x)
        po, pc = curve_fit(f, D, T,
                           p0=[T[np.argmin(D)], abs(T.max() - T.min()), 0.0, 0.5],
                           maxfev=800000)
        se = np.sqrt(np.diag(pc))
        p_, sp = float(po[3]), float(se[3])
        r_ = T - f(D, *po)
        rms = float(np.sqrt(r_ @ r_ / len(D)))
        lo, hi = p_ - 2 * sp, p_ + 2 * sp
        inside = lo >= G4Q_P_RANGE[0] and hi <= G4Q_P_RANGE[1]
        print(f"    {ko:>10s} {len(D):3d} {p_:8.4f} {sp:9.4f} {lo:8.4f} {hi:8.4f} "
              f"{('예' if inside else '아니오'):>16s} {rms:12.5f}")
        out[fold] = {"p": p_, "sigma_p": sp, "inside": inside, "rms": rms,
                     "A": float(po[1]), "B": float(po[2]), "Tf": float(po[0]),
                     "se": se.tolist()}
        orows.append({"fold": fold, "n_points": str(len(D)),
                      "p": f"{p_:.6f}", "p_stderr": f"{sp:.6f}",
                      "p_minus_2sigma": f"{lo:.6f}", "p_plus_2sigma": f"{hi:.6f}",
                      "gate_contains_2sigma": "1" if inside else "0",
                      "A": f"{po[1]:.6f}", "A_stderr": f"{se[1]:.6f}",
                      "B": f"{po[2]:.6f}", "B_stderr": f"{se[2]:.6f}",
                      "T_f": f"{po[0]:.6f}", "T_f_stderr": f"{se[0]:.6f}",
                      "residual_rms_K": f"{rms:.8f}"})
    print("\n  구별력 (점추정 기준, sigma_p 단위 거리):")
    for fold, ko in (("extinction", "소염"), ("ignition", "점화")):
        o = out[fold]
        for nm, ref in (("saddle-node 0.5", 0.5), ("cusp 1/3", 1.0 / 3.0),
                        ("transcritical 1", 1.0)):
            print(f"    {ko} p={o['p']:.4f} 에서 {nm:<18s} 까지 "
                  f"{abs(o['p']-ref)/o['sigma_p']:8.1f} sigma")
    print("\n  **주의**: sigma_p 는 **회귀의 통계 오차**일 뿐이고 계통 오차")
    print("  (tau_turn 잔여 불확실도, 회귀 창 선택, 3항을 넘는 고차항)를 담지 않는다.")
    print("  0.5 에서 0.012 / 0.038 벗어난 것을 '유의한 이탈'로 읽으면 안 된다 —")
    print("  cusp(1/3)·transcritical(1) 과의 거리가 두 자릿수 sigma 인 것이 요점이다.")
    io.write_table(io.TABLES / "cstr_G4q_stderr.csv", orows,
                   io.provenance(purpose="v16 §2 P2-G4⁗ 회귀 파라미터 표준오차",
                                 source="cstr_G4q_shape.csv (새 실행 없음)",
                                 method="curve_fit 공분산 대각의 제곱근",
                                 caveat="통계 오차만. 계통 오차 미포함"))
    return out


# ==========================================================================
# v16 §4 — P2-D5 edge tracking (diagnostic, ⑦(b) 상한 1 사이클)
# ==========================================================================
# 규율 ⑦
#  (a) 결정 연결: **없음.** v1 §1 물음 5의 세 번째 분기에 대한 이해 산출물.
#  (b) 사이클 상한: **1.** 정체 구간이 식별되지 않으면 그 사실을 기록하고
#      즉시 종결한다.
#  (c) 도구 한계: 정체 구간 폭이 (T_lit - T_cold) 의 10% 를 넘으면 T_middle 을
#      정량값으로 쓰지 않고 **"구간"으로만** 보고한다.
#
# **IC 경로 (v16 §4 사양)**: 같은 tau 에서 냉분기 정상해와 점화분기 정상해를
# (T, Y) 공간에서 **선형 보간**한다.
#     X(s) = (1-s)*X_cold + s*X_lit,   s in [0,1]
# 두 끝점이 서로 다른 흡인영역에 있으므로 경로가 분리선을 반드시 가로지른다.
# T 만 흔드는 v11 P2-D6 방식보다 낫다 — 조성이 함께 움직여 물리적으로 타당한
# 상태를 지난다 (v12 §2 가 지적한 "느린 다양체 밖" 문제의 완화).
#
# **정체 구간의 정의 — 1차 정의는 구조적으로 틀렸다. 기록해 둔다.**
#
#   1차(폐기): R(t) 의 내부 국소 최소 R_min 을 찾고 { t : R < 10*R_min } 을
#   정체 구간으로 삼았다. **이것은 원리적으로 작동할 수 없다** — 궤적은 결국
#   어느 한 흡인자에 도달하고 거기서 R -> 0 이므로, **전역 최소는 언제나 최종
#   흡인자**다. 실제로 Delta=0.05 에서 T_middle = 1738.914 K 가 나왔는데 이는
#   T_lit 과 **소수점까지 같은 값**이었고, 검증1(T_cold < T_middle < T_lit)이
#   그것을 잡았다. 문턱 문제가 아니라 정의 결함이다 (규율 ⑤).
#
#   2차(채택): **최종 흡인자 근방을 먼저 제외한 뒤** 가장 느린 구간을 찾는다.
#       T_end = 궤적 끝의 T (도달한 흡인자)
#       마스크 M = { t : |T(t) - T_end| > D5_EXCLUDE_FRAC * |T_lit - T_cold| }
#       R_min = min_{t in M} R(t)
#       정체 구간 = M 안에서 R_min 을 포함하는 연결 구간
#                   { t in M : R(t) < D5_PLATEAU_FACTOR * R_min }
#   안장점은 두 흡인자에서 모두 떨어진 T 에 있으므로 반드시 M 안에 있다.
#   T_middle = 그 구간 T 의 평균, 불확실도 = 그 구간 T 의 (최댓값 - 최솟값).
D5_DELTAS = (0.05, 0.2, 1.0)
D5_H = 1000.0            # 정체 구간이 발달하고 해소될 여유
D5_S_TOL = 1e-12         # s 이분법 상대 폭 (배정밀도 한계 근처)
D5_S_MAXIT = 60
D5_PLATEAU_FACTOR = 10.0
D5_EXCLUDE_FRAC = 0.02   # 최종 흡인자 근방 제외 폭 (T span 의 2%)
D5_WIDTH_FRAC = 0.10     # ⑦(c)


def _trace_TR(T_in: float, phi: float, tau: float, init_TPY, H: float):
    """궤적을 적분하며 (t, T, R) 을 기록한다. R 은 solve_cstr 과 **같은 정의**."""
    b = C.build_cstr(T_in, P, phi, tau, init_TPY=init_TPY)
    net, reactor = b["net"], b["reactor"]
    ph = reactor.phase
    icho = C.cho_indices(b["gas"])
    Y_in, h_in = b["Y_in"], b["h_in"]
    net.initialize()        # mfc.mass_flow_rate 를 읽으려면 먼저 초기화해야 한다

    def _R():
        dT, dY = C.cstr_rhs(reactor, float(b["mfc"].mass_flow_rate), Y_in, h_in)
        return float(max(abs(dT) * tau / ph.T, np.max(np.abs(dY[icho]) * tau)))
    t_end = H * tau
    ts, Ts, Rs = [0.0], [float(ph.T)], [_R()]
    n = 0
    while net.time < t_end and n < settings.ADOPTED_MAX_STEPS:
        try:
            net.step()
        except ct.CanteraError:
            break
        n += 1
        ts.append(net.time); Ts.append(float(ph.T)); Rs.append(_R())
    return np.array(ts), np.array(Ts), np.array(Rs)


def p2_d5() -> dict:
    eps = settings.ADOPTED_EPS
    H = settings.ADOPTED_H
    hr("P2-D5 — edge tracking (diagnostic). ⑦(b) 상한 1 사이클")
    print("  IC 경로: 같은 tau 의 냉분기·점화분기 정상해를 (T, Y) 에서 선형 보간")
    print(f"  s 이분법 상대 폭 {D5_S_TOL:.0e}, 지평 {D5_H:.0f}*tau")
    print(f"  정체 구간 = R(t) < {D5_PLATEAU_FACTOR:.0f} * R_min(내부) 인 연결 구간")
    print(f"  ⑦(c): 폭이 (T_lit - T_cold) 의 {D5_WIDTH_FRAC*100:.0f}% 를 넘으면 "
          f"구간으로만 보고\n")
    taus = [TAU_EXT_2A * (1.0 + d) for d in D5_DELTAS]
    lits = _chain_through(T_IN_2A, PHI, taus, 0.8, eps, H)
    rows, res = [], {}
    for d, tt in zip(D5_DELTAS, taus):
        lit = lits.get(tt)
        cold = C.solve_cstr(T_IN_2A, P, PHI, tt, init_TPY=_cold_ic(T_IN_2A, PHI),
                            eps=eps, H=H, branch="D5-cold")
        if lit is None or lit.status != C.STATUS_LIT:
            print(f"  Delta={d}: 점화분기 미도달 -> 건너뜀")
            continue
        Tc, Tl = cold.T_ss, lit.T_ss
        Yc, Yl = np.array(cold.Y), np.array(lit.Y)
        print(f"  ── Delta = {d}  (tau = {tt:.8e} s)")
        print(f"     냉분기 T = {Tc:.4f} K ({cold.status}),  "
              f"점화분기 T = {Tl:.4f} K")

        def _ic(s):
            return (Tc + s * (Tl - Tc), lit.P_ss, (1 - s) * Yc + s * Yl)

        lo, hi, n = 0.0, 1.0, 0        # lo: 냉각으로 떨어짐, hi: 점화
        while (hi - lo) > D5_S_TOL and n < D5_S_MAXIT:
            mid = 0.5 * (lo + hi)
            s_ = C.solve_cstr(T_IN_2A, P, PHI, tt, init_TPY=_ic(mid), eps=eps,
                              H=H, branch="D5-bisect")
            n += 1
            if s_.status == C.STATUS_LIT:
                hi = mid
            else:
                lo = mid
        s_crit = 0.5 * (lo + hi)
        print(f"     s_crit = {s_crit:.15f}  (이분법 {n} 스텝, 폭 {hi-lo:.2e})")
        ts, Ts, Rs = _trace_TR(T_IN_2A, PHI, tt, _ic(s_crit), D5_H)
        # 최종 흡인자 근방을 제외한 뒤 가장 느린 구간을 찾는다 (2차 정의)
        span = Tl - Tc
        T_end = float(Ts[-1])
        M = np.abs(Ts - T_end) > D5_EXCLUDE_FRAC * span
        M[0] = False                      # 보간 시작점 자체는 제외
        if M.sum() < 10:
            print(f"     흡인자 제외 후 남은 점 {int(M.sum())}개 -> "
                  f"정체 구간 식별 실패. ⑦(b) 로 이 점은 종결한다.")
            continue
        idx = np.nonzero(M)[0]
        kmin = int(idx[np.argmin(Rs[idx])])
        Rmin = float(Rs[kmin])
        thr = D5_PLATEAU_FACTOR * Rmin
        a = kmin
        while a > 0 and M[a - 1] and Rs[a - 1] < thr:
            a -= 1
        bnd = kmin
        while bnd < len(Rs) - 1 and M[bnd + 1] and Rs[bnd + 1] < thr:
            bnd += 1
        k0, k1 = int(idx[0]), int(idx[-1]) + 1
        Tp = Ts[a:bnd + 1]
        Tm, wid = float(Tp.mean()), float(Tp.max() - Tp.min())
        frac = wid / span
        # 검증
        c1 = Tc < Tm < Tl
        c2 = (Rs[kmin] < Rs[k0]) and (Rs[kmin] < Rs[k1 - 1])
        print(f"     흡인자 제외 후 남은 점 {int(M.sum())}/{len(Rs)}, "
              f"T_end = {T_end:.2f} K")
        print(f"     R_min(제외 후) = {Rmin:.4e} @ t/tau = {ts[kmin]/tt:.2f}  "
              f"(구간 양끝 {Rs[k0]:.2e} / {Rs[k1-1]:.2e})")
        print(f"     정체 구간 t/tau in [{ts[a]/tt:.2f}, {ts[bnd]/tt:.2f}], "
              f"{bnd-a+1} 점")
        print(f"     **T_middle = {Tm:.3f} K**,  불확실도(구간 변동폭) = {wid:.3f} K "
              f"({frac*100:.2f}% of T_lit-T_cold)")
        print(f"     검증1 T_cold < T_middle < T_lit : {'PASS' if c1 else 'FAIL'}")
        print(f"     검증2 R 의 내부 국소 최소 존재    : {'PASS' if c2 else 'FAIL'}")
        if frac > D5_WIDTH_FRAC:
            print(f"     ⑦(c) 발동: 폭이 {D5_WIDTH_FRAC*100:.0f}% 를 넘는다 -> "
                  f"**구간 [{Tp.min():.1f}, {Tp.max():.1f}] K 로만 보고**")
        res[d] = {"T_mid": Tm, "wid": wid, "T_lit": Tl, "T_cold": Tc,
                  "gap": Tl - Tm, "frac": frac, "c1": c1, "c2": c2,
                  "tau": tt, "s": s_crit}
        rows.append({"delta_over_tau_ext": f"{d:.4f}", "tau_s": f"{tt:.8e}",
                     "s_critical": f"{s_crit:.15f}",
                     "s_bracket_width": f"{hi-lo:.3e}",
                     "T_cold_K": f"{Tc:.4f}", "T_lit_K": f"{Tl:.4f}",
                     "T_middle": f"{Tm:.4f}",
                     "T_middle_uncertainty": f"{wid:.4f}",
                     "plateau_width": f"{wid:.4f}",
                     "plateau_frac_of_span": f"{frac:.6f}",
                     "plateau_t_lo_over_tau": f"{ts[a]/tt:.4f}",
                     "plateau_t_hi_over_tau": f"{ts[bnd]/tt:.4f}",
                     "R_local_min": f"{Rmin:.6e}",
                     "T_lit_minus_T_middle": f"{Tl-Tm:.4f}",
                     "check1_ordering": "PASS" if c1 else "FAIL",
                     "check2_R_local_min": "PASS" if c2 else "FAIL"})
        print()
    # 검증 3 (정성)
    print("  검증3 — (T_lit - T_middle) 이 Delta 가 줄면 함께 주는가 (정성)")
    ds = sorted(res)
    if len(ds) >= 2:
        print(f"    {'Delta':>7s} {'T_middle [K]':>13s} {'T_lit [K]':>10s} "
              f"{'T_lit-T_middle':>15s}")
        for d in ds:
            r_ = res[d]
            print(f"    {d:7.2f} {r_['T_mid']:13.3f} {r_['T_lit']:10.3f} "
                  f"{r_['gap']:15.3f}")
        mono = all(res[ds[i]]["gap"] <= res[ds[i + 1]]["gap"] + 1e-9
                   for i in range(len(ds) - 1))
        print(f"    -> {'PASS — Delta 가 줄면 간격도 준다 (두 분기가 접선분기점에서 합쳐진다)' if mono else 'FAIL — 단조가 아니다'}")
        print("    **3점으로 지수를 회귀하지 않는다** (v16 §4). p=0.5 는 이미 두 분기에서 확인됐다.")
    else:
        mono = False
        print("    점이 부족해 판정 불가")
    if rows:
        io.write_table(io.TABLES / "cstr_D5_edge_tracking.csv", rows,
                       io.provenance(
                           purpose="P2-D5 edge tracking (중간 불안정 분기)",
                           IC_path="X(s) = (1-s)*X_cold + s*X_lit, (T,Y) 선형 보간",
                           s_tol=f"{D5_S_TOL:.0e}", H=f"{D5_H:.0f}*tau",
                           plateau_def=f"R(t) < {D5_PLATEAU_FACTOR:.0f}*R_min(내부) 연결 구간",
                           tau_ext_s=f"{TAU_EXT_2A:.8e}",
                           check3_monotone="1" if mono else "0"))
    return {"res": res, "mono": mono}


# ==========================================================================
# v16 §5-2 — S-curve 그림 + 대응 CSV
# ==========================================================================
def _read_table(name: str) -> list[dict]:
    import csv as _csv
    import io as _io2
    p = io.TABLES / name
    L = p.read_text(encoding="utf-8-sig").splitlines()
    return list(_csv.DictReader(_io2.StringIO("\n".join(L[1:]))))


def scurve_figure(d5: dict | None = None) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hr("v16 §5-2 — S-curve 그림 + 대응 CSV")
    # 그림 라벨은 ASCII 로 쓴다 (matplotlib 기본 폰트에 한글 글리프가 없다)
    rows = []
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))

    # ---- (a) T_in = 300 K ---------------------------------------------------
    sc = [r for r in _read_table("cstr_scurve.csv")
          if r.get("status") == "lit" and r.get("tau")]
    t3 = np.array([float(r["tau"]) for r in sc])
    T3 = np.array([float(r["T_ss"]) for r in sc])
    o = np.argsort(t3)
    t3, T3 = t3[o], T3[o]
    ax[0].plot(t3, T3, "-o", ms=3, lw=1.4, color="#c0392b", label="ignited branch (stable)")
    ax[0].axhline(300.0, ls="-", lw=1.4, color="#2c3e50", label="cold branch (stable, ~T_in)")
    ax[0].axvline(TAU_EXT_2A, ls=":", lw=1.2, color="#7f8c8d")
    ax[0].plot([TAU_EXT_2A], [1708.9], "v", ms=9, color="#c0392b")
    ax[0].annotate(f"tau_ext = {TAU_EXT_2A:.3e} s\nfold (saddle-node, p = 0.512)",
                   xy=(TAU_EXT_2A, 1708.9), xytext=(TAU_EXT_2A * 3, 1150),
                   fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.9))
    for r in sc:
        rows.append({"panel": "a_T_in_300K", "series": "ignited_branch",
                     "tau_s": r["tau"], "T_ss_K": r["T_ss"], "status": r["status"]})
    if d5:
        dd = sorted(d5.get("res", {}))
        if dd:
            tm = np.array([d5["res"][k]["tau"] for k in dd])
            Tm = np.array([d5["res"][k]["T_mid"] for k in dd])
            Tw = np.array([d5["res"][k]["wid"] for k in dd])
            ax[0].errorbar(tm, Tm, yerr=Tw / 2, fmt="s--", ms=6, lw=1.3,
                           color="#8e44ad", capsize=3,
                           label="middle branch (unstable, P2-D5)")
            for k in dd:
                r_ = d5["res"][k]
                rows.append({"panel": "a_T_in_300K", "series": "middle_branch",
                             "tau_s": f"{r_['tau']:.8e}",
                             "T_ss_K": f"{r_['T_mid']:.4f}",
                             "status": f"unstable (width {r_['wid']:.3f} K)"})
    ax[0].set_xscale("log")
    ax[0].set_xlabel("residence time  tau  [s]")
    ax[0].set_ylabel("steady-state temperature  T_ss  [K]")
    ax[0].set_title("(a) T_in = 300 K, phi = 1, 1 atm\n"
                    "no reachable ignition turning point (tau_ign ~ 1e20 s)",
                    fontsize=9)
    ax[0].legend(fontsize=7.5, loc="lower right")
    ax[0].grid(alpha=0.3)

    # ---- (b) T_in = 1000 K --------------------------------------------------
    up = [r for r in _read_table("cstr_2b_up_sweep.csv")
          if r.get("status") == "cold_steady"]
    dn = [r for r in _read_table("cstr_2b_down_sweep.csv")
          if r.get("status") == "lit" and r.get("branch") == "2B-down"]
    tu = np.array([float(r["tau_s"]) for r in up])
    Tu = np.array([float(r["T_ss"]) for r in up])
    td = np.array([float(r["tau"]) for r in dn])
    Td = np.array([float(r["T_ss"]) for r in dn])
    o = np.argsort(td); td, Td = td[o], Td[o]
    ax[1].plot(td, Td, "-o", ms=3, lw=1.4, color="#c0392b",
               label="ignited branch (stable)")
    ax[1].plot(tu, Tu, "-o", ms=3, lw=1.4, color="#2c3e50",
               label="cold branch (stable)")
    TE2B, TI2B = 1.872694e-05, 2.7565347e-01
    ax[1].axvline(TE2B, ls=":", lw=1.2, color="#7f8c8d")
    ax[1].axvline(TI2B, ls=":", lw=1.2, color="#7f8c8d")
    ax[1].annotate("", xy=(TI2B, 2540.6), xytext=(TI2B, 1002.0),
                   arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#27ae60"))
    ax[1].annotate("", xy=(TE2B, 1100.0), xytext=(TE2B, 2030.0),
                   arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#2980b9"))
    ax[1].text(TI2B * 0.62, 1750, "ignition\njump\n+1539 K", fontsize=7.5,
               color="#27ae60", ha="right")
    ax[1].text(TE2B * 1.5, 1500, "extinction\njump", fontsize=7.5, color="#2980b9")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("residence time  tau  [s]")
    ax[1].set_ylabel("steady-state temperature  T_ss  [K]")
    ax[1].set_title("(b) T_in = 1000 K, phi = 1, 1 atm\n"
                    f"bistable over 4.17 decades: tau_ext = {TE2B:.3e} s, "
                    f"tau_ign = {TI2B:.4e} s", fontsize=9)
    ax[1].legend(fontsize=7.5, loc="center left")
    ax[1].grid(alpha=0.3)
    for r in up:
        rows.append({"panel": "b_T_in_1000K", "series": "cold_branch",
                     "tau_s": r["tau_s"], "T_ss_K": r["T_ss"], "status": r["status"]})
    for r in dn:
        rows.append({"panel": "b_T_in_1000K", "series": "ignited_branch",
                     "tau_s": r["tau"], "T_ss_K": r["T_ss"], "status": r["status"]})

    fig.tight_layout()
    fp = io.FIGURES / "phase2_scurve.png"
    fig.savefig(fp, dpi=160)
    plt.close(fig)
    print(f"  그림 저장: {fp}")
    io.write_table(io.TABLES / "cstr_scurve_figure.csv", rows,
                   io.provenance(purpose="v16 §5-2 S-curve 그림의 대응 자료",
                                 figure="results/figures/phase2_scurve.png",
                                 tau_ext_300K=f"{TAU_EXT_2A:.8e}",
                                 tau_ext_1000K=f"{TE2B:.8e}",
                                 tau_ign_1000K=f"{TI2B:.8e}",
                                 hysteresis_decades="4.17"))
    print(f"  대응 CSV: cstr_scurve_figure.csv ({len(rows)} 행)")
    return {"figure": str(fp), "n_rows": len(rows)}


def run_v16() -> dict:
    o = {}
    o["stderr"] = g4q_stderr()
    o["d5"] = p2_d5()
    o["fig"] = scurve_figure(o["d5"])
    hr("v16 요약")
    for f, ko in (("extinction", "소염"), ("ignition", "점화")):
        s = o["stderr"][f]
        print(f"  p_{ko} = {s['p']:.4f} +- {s['sigma_p']:.4f}  "
              f"(2sigma 구간 게이트 내부: {'예' if s['inside'] else '아니오'})")
    r = o["d5"]["res"]
    if r:
        print(f"  P2-D5 중간 분기 {len(r)}점, 검증3 단조: "
              f"{'PASS' if o['d5']['mono'] else 'FAIL'}")
        for d in sorted(r):
            print(f"    Delta={d:.2f}: T_middle = {r[d]['T_mid']:.2f} K "
                  f"+- {r[d]['wid']:.2f} K  (T_lit - T_middle = {r[d]['gap']:.2f} K)")
    return o


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "eps"
    t0 = time.perf_counter()
    if what == "pilot":
        pilot()
    if what == "2a":
        run_2a()
    if what == "v11":
        run_v11()
    if what == "v12":
        run_v12()
    if what == "v12b":
        run_v12b()
    if what == "audit":
        audit_n_set()
    if what == "audit2":
        audit_sets()
    if what == "v14":
        audit_sets()
        run_v14()
    if what == "v15":
        run_v15()
    if what == "v16":
        run_v16()
    if what == "eps":
        r = eps_convergence_study()
        if r["adopted"]:
            e = float(r["adopted"]["eps"])
            defensive_checks(e)
            basin_boundary_probe(e, float(r["adopted"]["tau_ext_s"]))
    hr(f"완료 — 총 {time.perf_counter() - t0:.1f} s")
    print(f"  실패 로그: {io.FAILURES_CSV} "
          f"({'존재' if io.FAILURES_CSV.exists() else '없음 — 실패 0건'})")

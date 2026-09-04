"""v5 §8 작업 묶음 — 율속 감도, T 비단조 원인, crossover 직접 계산.

실행:
    python run_v5.py sens       # §7.1 율속 감도 실험 (§8.4-2 종결)
    python run_v5.py tmono      # §7.2 T 비단조 원인 규명
    python run_v5.py crossover  # §7.3 crossover 직접 계산
    python run_v5.py all
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cantera as ct
import numpy as np

from src import io_utils as io
from src import sensitivity as sens
from src import settings
from src.batch import STATUS_IGNITED, ignition_delay
from src.mech import make_gas

warnings.filterwarnings("ignore")

ATM = ct.one_atm
CONSTANT = "V"


def hr(t: str) -> None:
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


# ==========================================================================
# v5 §7.1 — 율속 감도 실험 (§8.4-2 종결)
# ==========================================================================
# 조건 선정 기록 (전제 (iv) 준수):
#   v5 §7.1은 (2200, 1.5, 1 atm)과 (2200, 1.5, 40 atm)을 지정했다.
#   그런데 후자는 τ_r 지수회귀 R² = 0.9014 < 0.95 로 **전제 (iv)를 위반**한다
#   (v5 §4: τ_r 은 R² > 0.95 인 조건에만 쓴다). 따라서 제외하고 대체한다:
#     · (2200, 1.5, 20 atm) R² = 0.96226 — 같은 φ에서 전제를 만족하는 최고압
#     · (2200, 0.5, 40 atm) R² = 0.99991 — 진짜 40 atm 이고 삼체 turnover
#       비율이 가장 큰 조건(1.58%)
#   이러면 "저압 vs 고압에서 삼체 비중이 크게 다른 두 점"이라는 지정의 의도를
#   유지하면서 전제를 지킨다.
SENS_CONDITIONS = [
    ("A_1atm",   2200.0, 1.5,  1.0, "v5 §7.1 지정 조건"),
    ("B_20atm",  2200.0, 1.5, 20.0, "지정된 40 atm/φ1.5 대체 (R²=0.9014 < 0.95)"),
    ("C_40atm",  2200.0, 0.5, 40.0, "진짜 40 atm. 삼체 turnover 비율 최대(1.58%)"),
]
DELTA_MAIN = 0.10
DELTA_CONV = (0.05, 0.20)
N_TOP_CONV = 5


def _turnover_top(T: float, Patm: float, phi: float, n: int = 8) -> list[int]:
    """완화 구간의 OH turnover 상위 n개 반응 인덱스 (v4 §8.4-1과 같은 정의)."""
    import run_phase1 as rp
    d = rp._jacobian_state(T, Patm, phi, CONSTANT)
    g = make_gas(T, Patm * ATM, phi)
    rct = ct.IdealGasReactor(g, energy="on", clone=True)
    net = ct.ReactorNet([rct])
    net.rtol, net.atol = settings.ADOPTED_RTOL, settings.ADOPTED_ATOL
    net.advance(d["t_eval"])
    ph = rct.phase
    i = ph.species_index("OH")
    nu = np.array([ph.product_stoich_coeff(i, j) - ph.reactant_stoich_coeff(i, j)
                   for j in range(ph.n_reactions)])
    turn = (ph.forward_rates_of_progress + ph.reverse_rates_of_progress) * nu ** 2
    return [int(x) for x in np.argsort(-turn)[:n]]


def sensitivity_experiment() -> dict:
    hr("v5 §7.1  율속 감도 실험 — S_j = ∂ln τ_r / ∂ln k_j")
    print("  set_multiplier는 k_f 와 k_r 을 함께 스케일하므로 평형은 불변이다.")
    print("  (검증: 전 반응 ×1.1에서 X_OH_eq, T_eq 가 비트 단위로 동일)")
    print("  합 규칙: 전 반응 동시 λ배 -> τ_r → τ_r/λ  =>  Σ_j S_j = −1 (정확히)\n")

    gas = ct.Solution("gri30.yaml")
    nR = gas.n_reactions
    all_rows, summary = [], []

    for tag, T, phi, Patm, why in SENS_CONDITIONS:
        P = Patm * ATM
        hr(f"조건 {tag}: T0={T:.0f} K, φ={phi}, P={Patm:.0f} atm  ({why})")
        tau0, r2_0, st0 = sens.measure_tau_r(T, P, phi, CONSTANT)
        print(f"  기준 τ_r = {tau0:.6e} s, 지수회귀 R² = {r2_0:.5f}  "
              f"-> 전제 (iv) {'만족' if r2_0 > sens.TAU_R_R2_MIN else '위반'}")

        # --- S1: 전역 스케일 자기검증 ------------------------------------
        Sg, _ = sens.global_scaling_check(T, P, phi, DELTA_MAIN, nR, CONSTANT)
        s1_ok = abs(Sg + 1.0) < sens.SUM_RULE_TOL
        print(f"\n  [S1 gate] 전 반응 동시 스케일 d ln τ_r/d ln λ = {Sg:+.6f} "
              f"(이론 −1), |S+1| = {abs(Sg+1):.6f} < {sens.SUM_RULE_TOL} "
              f"-> {'PASS' if s1_ok else 'FAIL'}")

        # --- 전 반응 감도 스캔 --------------------------------------------
        print(f"\n  전 {nR}개 반응 감도 스캔 (δ = {DELTA_MAIN})...")
        t0 = time.perf_counter()
        S = np.full(nR, np.nan)
        for j in range(nR):
            S[j], _ = sens.logsens(T, P, phi, j, DELTA_MAIN, CONSTANT)
            if (j + 1) % 80 == 0:
                el = time.perf_counter() - t0
                print(f"    {j+1:3d}/{nR}  {el:5.1f} s  "
                      f"(잔여 {el/(j+1)*(nR-j-1):5.1f} s)")
        wall = time.perf_counter() - t0
        Ssum = float(np.nansum(S))
        print(f"    완료 {wall:.1f} s.  Σ_j S_j (직접 합산) = {Ssum:+.6f}, "
              f"전역 스케일 값 = {Sg:+.6f},  차 = {abs(Ssum - Sg):.6f}")

        # --- 그룹 분해 ------------------------------------------------------
        types = [gas.reaction(j).reaction_type for j in range(nR)]
        is3 = np.array([("three-body" in t) or ("falloff" in t) for t in types])
        S3 = float(np.nansum(S[is3]))
        S2g = float(np.nansum(S[~is3]))
        print(f"\n  [S2 diagnostic] 그룹별 Σ S_j")
        print(f"    삼체 + falloff  ({int(is3.sum()):3d}개): {S3:+.6f}  "
              f"({S3/Ssum*100:5.1f}% of total)")
        print(f"    이분자 (그 외)  ({int((~is3).sum()):3d}개): {S2g:+.6f}  "
              f"({S2g/Ssum*100:5.1f}% of total)")
        print(f"    -> 삼체 율속이면 삼체 그룹이 ≈ −1, 이분자 율속이면 정반대")

        # --- 상위 반응 -------------------------------------------------------
        order = np.argsort(S)          # 가장 음수인 것이 율속 (k↑ -> τ_r↓)
        print(f"\n  감도 상위 (|S_j| 큰 순, 음수 = k를 키우면 완화가 빨라짐):")
        print(f"    {'순위':>4s} {'idx':>4s} {'S_j':>10s} {'누적%':>8s} "
              f"{'반응식':<34s} {'반응형':>22s}")
        cum = 0.0
        top_idx = [int(j) for j in np.argsort(-np.abs(S))[:12]]
        for rank, j in enumerate(top_idx, 1):
            cum += S[j]
            print(f"    {rank:>4d} {j:>4d} {S[j]:>10.5f} {cum/Ssum*100:>7.1f}% "
                  f"{gas.reaction(j).equation:<34s} {types[j]:>22s}")

        for j in range(nR):
            if np.isfinite(S[j]) and abs(S[j]) >= 1e-4:
                all_rows.append({
                    "condition": tag, "T0_K": T, "phi": phi, "P_atm": Patm,
                    "reaction_index": j, "equation": gas.reaction(j).equation,
                    "reaction_type": types[j],
                    "is_three_body_or_falloff": bool(is3[j]),
                    "S_j": f"{S[j]:.8f}", "delta": DELTA_MAIN,
                    "tau_r_base_s": f"{tau0:.8e}", "tau_r_r2": f"{r2_0:.6f}"})

        # --- S3: 대조군 ------------------------------------------------------
        sel = sens.select_reactions(gas, top_idx[:8])
        ctrl = sel["control"]
        print(f"\n  [S3 gate] 대조군 3개 (라디칼 풀 무관): |S_j| < {sens.CONTROL_TOL}")
        s3_ok = True
        for j in ctrl:
            ok = abs(S[j]) < sens.CONTROL_TOL
            s3_ok &= ok
            print(f"    idx {j:3d}  S = {S[j]:+.6f}  "
                  f"{gas.reaction(j).equation:<34s} -> {'PASS' if ok else 'FAIL'}")

        # --- S4: 섭동 크기 수렴 ---------------------------------------------
        print(f"\n  [S4 gate] 상위 {N_TOP_CONV}개의 δ 수렴 "
              f"({DELTA_CONV[0]} ↔ {DELTA_CONV[1]}, 10% 이내)")
        top5 = [int(j) for j in np.argsort(-np.abs(S))[:N_TOP_CONV]]
        s4_ok = True
        print(f"    {'idx':>4s} {'S(5%)':>10s} {'S(10%)':>10s} {'S(20%)':>10s} "
              f"{'|Δ|/|S| 5↔20':>13s} {'판정':>6s} {'반응식':<32s}")
        for j in top5:
            Sa, _ = sens.logsens(T, P, phi, j, DELTA_CONV[0], CONSTANT)
            Sb, _ = sens.logsens(T, P, phi, j, DELTA_CONV[1], CONSTANT)
            rel = abs(Sb - Sa) / max(abs(Sa), 1e-12)
            ok = rel < sens.STEP_CONV_TOL
            s4_ok &= ok
            print(f"    {j:>4d} {Sa:>10.5f} {S[j]:>10.5f} {Sb:>10.5f} "
                  f"{rel:>12.4f} {'PASS' if ok else 'FAIL':>6s} "
                  f"{gas.reaction(j).equation:<32s}")
            all_rows.append({
                "condition": tag, "T0_K": T, "phi": phi, "P_atm": Patm,
                "reaction_index": j, "equation": gas.reaction(j).equation,
                "reaction_type": types[j],
                "is_three_body_or_falloff": bool(is3[j]),
                "S_j": f"{Sa:.8f}", "delta": DELTA_CONV[0],
                "tau_r_base_s": f"{tau0:.8e}", "tau_r_r2": f"{r2_0:.6f}"})
            all_rows.append({
                "condition": tag, "T0_K": T, "phi": phi, "P_atm": Patm,
                "reaction_index": j, "equation": gas.reaction(j).equation,
                "reaction_type": types[j],
                "is_three_body_or_falloff": bool(is3[j]),
                "S_j": f"{Sb:.8f}", "delta": DELTA_CONV[1],
                "tau_r_base_s": f"{tau0:.8e}", "tau_r_r2": f"{r2_0:.6f}"})

        summary.append({
            "condition": tag, "T0_K": T, "phi": phi, "P_atm": Patm,
            "reason": why,
            "tau_r_base_s": f"{tau0:.8e}", "tau_r_r2": f"{r2_0:.6f}",
            "premise_iv_ok": bool(r2_0 > sens.TAU_R_R2_MIN),
            "S_global": f"{Sg:.8f}", "sum_S_direct": f"{Ssum:.8f}",
            "S1_abs_dev": f"{abs(Sg + 1.0):.8f}", "S1_pass": s1_ok,
            "sum_S_three_body_falloff": f"{S3:.8f}",
            "sum_S_bimolecular": f"{S2g:.8f}",
            "frac_three_body": f"{S3/Ssum:.6f}",
            "S3_control_pass": s3_ok, "S4_step_conv_pass": s4_ok,
            "top1_equation": gas.reaction(top_idx[0]).equation,
            "top1_S": f"{S[top_idx[0]]:.6f}",
            "n_reactions_scanned": nR, "scan_wall_s": f"{wall:.1f}"})

    io.write_table(io.TABLES / "rate_limiting_sensitivity.csv", all_rows,
                   io.provenance(purpose="v5 §7.1 율속 대수감도 S_j = dln(tau_r)/dln(k_j)",
                                 method="중심차분, set_multiplier (평형 불변)",
                                 constant=CONSTANT,
                                 rtol=settings.ADOPTED_RTOL,
                                 atol=settings.ADOPTED_ATOL,
                                 premise_iv="tau_r 지수회귀 R2 > 0.95 인 조건만 사용"))
    io.write_table(io.TABLES / "rate_limiting_summary.csv", summary,
                   io.provenance(purpose="v5 §7.1 조건별 게이트 판정과 그룹 분해",
                                 sum_rule="Sum_j S_j = -1 (정확)"))

    hr("§7.1 판정 요약")
    print(f"  {'조건':>9s} {'P[atm]':>7s} {'R²(τ_r)':>9s} {'S_global':>10s} "
          f"{'S1':>5s} {'S3':>5s} {'S4':>5s} {'Σ S 삼체':>10s} {'Σ S 이분자':>11s} "
          f"{'삼체 몫':>8s}")
    for s in summary:
        print(f"  {s['condition']:>9s} {s['P_atm']:7.0f} "
              f"{float(s['tau_r_r2']):9.5f} {float(s['S_global']):+10.5f} "
              f"{'PASS' if s['S1_pass'] else 'FAIL':>5s} "
              f"{'PASS' if s['S3_control_pass'] else 'FAIL':>5s} "
              f"{'PASS' if s['S4_step_conv_pass'] else 'FAIL':>5s} "
              f"{float(s['sum_S_three_body_falloff']):+10.5f} "
              f"{float(s['sum_S_bimolecular']):+11.5f} "
              f"{float(s['frac_three_body'])*100:7.1f}%")
    return {"summary": summary, "rows": all_rows}


# ==========================================================================
# §7.1 부속 — 대규모 섭동 교차검증
# ==========================================================================
# 감도 스캔이 `N + NO <=> N2 + O` 를 율속으로 지목했다 (S = -0.68 ~ -0.78,
# 전체의 65~75%). 예상 밖의 결과이므로 **미소 섭동의 선형 응답을 큰 섭동으로
# 외삽해 확인**한다. S가 참이면
#       tau_r(λ·k) / tau_r(k) = λ^S
# 가 λ = 0.1, 10 에서도 대략 성립해야 한다 (지수 응답이 국소적이지 않다면 어긋난다).
#
# 규율 ⑥:
#  (i)  실패 모드: 큰 섭동에서 λ^S 예측이 크게 어긋남(응답이 비선형) /
#       섭동 후 tau_r 의 R² 가 0.95 아래로 떨어짐(전제 (iv) 위반)
#  (ii) 독립성: S는 δ=0.1 중심차분, 이 검증은 λ=0.1/10 의 독립 측정
#  (iii) 구별력: "177이 진짜 율속" vs "미소 섭동의 수치 잡음이 만든 인공물"
#  (iv) 전제: tau_r 이 단일 시간척도. 탐지 = 섭동 후 R² 확인
LARGE_PERTURB = (0.1, 0.3, 3.0, 10.0)


def sensitivity_crosscheck() -> list[dict]:
    hr("§7.1 부속 — 대규모 섭동 교차검증 (N + NO <=> N2 + O)")
    gas = ct.Solution("gri30.yaml")
    J_ZELDO = [j for j in range(gas.n_reactions)
               if gas.reaction(j).equation.replace(" ", "") in
               ("N+NO<=>N2+O", "N+O2<=>NO+O", "N+OH<=>H+NO")]
    j177 = [j for j in J_ZELDO
            if gas.reaction(j).equation.replace(" ", "") == "N+NO<=>N2+O"][0]
    print(f"  확장 Zeldovich 3반응: "
          + ", ".join(f"[{j}] {gas.reaction(j).equation}" for j in J_ZELDO))
    print(f"  주 대상: [{j177}] {gas.reaction(j177).equation}\n")

    rows = []
    for tag, T, phi, Patm, _ in SENS_CONDITIONS:
        P = Patm * ATM
        tau0, r2_0, _ = sens.measure_tau_r(T, P, phi, CONSTANT)
        # 감도 스캔에서 얻은 S 를 다시 잰다 (같은 δ=0.1)
        S177, _ = sens.logsens(T, P, phi, j177, DELTA_MAIN, CONSTANT)
        print(f"  [{tag}] T0={T:.0f} φ={phi} P={Patm:.0f} atm, "
              f"τ_r0 = {tau0:.5e} s, S(177) = {S177:+.5f}")
        print(f"    {'λ':>6s} {'τ_r(λk) [s]':>13s} {'실측 비':>10s} "
              f"{'예측 λ^S':>10s} {'상대차':>9s} {'R²':>8s} {'상태':>12s}")
        for lam in LARGE_PERTURB:
            tl, r2l, stl = sens.measure_tau_r(T, P, phi, CONSTANT, {j177: lam})
            meas = tl / tau0
            pred = lam ** S177
            rel = abs(meas - pred) / pred
            print(f"    {lam:6.2f} {tl:13.5e} {meas:10.4f} {pred:10.4f} "
                  f"{rel:9.4f} {r2l:8.5f} {stl:>12s}")
            rows.append({"condition": tag, "T0_K": T, "phi": phi, "P_atm": Patm,
                         "target": gas.reaction(j177).equation,
                         "lambda": lam, "tau_r_s": f"{tl:.8e}",
                         "ratio_measured": f"{meas:.6f}",
                         "ratio_predicted_lambda_pow_S": f"{pred:.6f}",
                         "rel_dev": f"{rel:.6f}", "S_used": f"{S177:.6f}",
                         "tau_r_r2": f"{r2l:.6f}", "status": stl})
        # 확장 Zeldovich 3반응 전체를 끄면?
        toff, r2off, stoff = sens.measure_tau_r(T, P, phi, CONSTANT,
                                                {j: 1e-3 for j in J_ZELDO})
        print(f"    Zeldovich 3반응 ×1e-3: τ_r = {toff:.5e} s "
              f"(기준 대비 {toff/tau0:.2f}배), R² = {r2off:.5f} ({stoff})")
        rows.append({"condition": tag, "T0_K": T, "phi": phi, "P_atm": Patm,
                     "target": "extended Zeldovich x3 (모두 1e-3배)",
                     "lambda": 1e-3, "tau_r_s": f"{toff:.8e}",
                     "ratio_measured": f"{toff/tau0:.6f}",
                     "ratio_predicted_lambda_pow_S": "n/a",
                     "rel_dev": "n/a", "S_used": "n/a",
                     "tau_r_r2": f"{r2off:.6f}", "status": stoff})
        print()

    io.write_table(io.TABLES / "sensitivity_crosscheck.csv", rows,
                   io.provenance(purpose="v5 §7.1 부속 — 대규모 섭동 교차검증",
                                 target="N + NO <=> N2 + O",
                                 test="tau_r(lam*k)/tau_r(k) = lam^S 가 lam=0.1~10에서 성립하는가",
                                 constant=CONSTANT))
    return rows


# ==========================================================================
# v5 §7.2 — T 비단조 원인 규명
# ==========================================================================
TMONO_T0, TMONO_PHI, TMONO_PATM = 2200.0, 1.5, 1.0


def _trace_T(T0, Patm, phi, multipliers=None, t_end=1.0, n=400):
    """T(t)와 상태를 훑는다. (t, T, 반응기) 반환."""
    S = settings
    g = make_gas(T0, Patm * ATM, phi)
    if multipliers:
        for j, lam in multipliers.items():
            g.set_multiplier(float(lam), int(j))
    r = ct.IdealGasReactor(g, energy="on", clone=True)
    net = ct.ReactorNet([r]); net.rtol, net.atol = S.ADOPTED_RTOL, S.ADOPTED_ATOL
    ts = np.logspace(-8, np.log10(t_end), n)
    T = np.empty(n)
    for k, tt in enumerate(ts):
        net.advance(float(tt))
        T[k] = r.phase.T
    return ts, T, r


def _n_bearing_reactions(gas: ct.Solution) -> list[int]:
    """N 함유 종이 반응물/생성물로 등장하는 모든 반응 (제3체 M은 제외)."""
    n_species = {s for s in gas.species_names
                 if gas.species(s).composition.get("N", 0) > 0}
    out = []
    for j in range(gas.n_reactions):
        sp = set(gas.reaction(j).reactants) | set(gas.reaction(j).products)
        if sp & n_species:
            out.append(j)
    return out


def t_nonmonotonic() -> dict:
    hr("v5 §7.2  T 비단조 원인 규명")
    T0, phi, Patm = TMONO_T0, TMONO_PHI, TMONO_PATM
    print(f"  조건: T0={T0:.0f} K, φ={phi}, P={Patm:.0f} atm, 정적 단열")
    print("  현상: T가 T_eq를 초과했다가 정확히 되돌아온다.")
    print("  논거: 라디칼 재결합은 발열이므로 그것만 있으면 T는 아래에서 단조 접근한다.")
    print("        되돌아온다는 것은 **재결합보다 느린 흡열 과정**이 있다는 뜻이다.\n")

    gas = ct.Solution("gri30.yaml")
    eq = make_gas(T0, Patm * ATM, phi); eq.equilibrate("UV")
    ts, T, r = _trace_T(T0, Patm, phi)
    k = int(np.argmax(T))
    over_full = float(T.max() - T[-1])
    print(f"  [full mech] T_eq(UV) = {eq.T:.4f} K, T_max = {T.max():.4f} K "
          f"@ t = {ts[k]:.4e} s, T(1 s) = {T[-1]:.4f} K")
    print(f"              초과폭 T_max − T(1 s) = {over_full:+.4f} K")

    # --- (1) 에너지 분해 (해석적 RHS, 유한차분 금지) ----------------------
    # 하강 구간에서 T가 T_max -> T_final 의 중간까지 내려온 시점을 고른다
    T_half = 0.5 * (T.max() + T[-1])
    after = np.nonzero((np.arange(len(T)) > k) & (T <= T_half))[0]
    t_eval = float(ts[after[0]])
    S = settings
    g2 = make_gas(T0, Patm * ATM, phi)
    r2 = ct.IdealGasReactor(g2, energy="on", clone=True)
    net2 = ct.ReactorNet([r2]); net2.rtol, net2.atol = S.ADOPTED_RTOL, S.ADOPTED_ATOL
    net2.advance(t_eval)
    ph = r2.phase
    w = ph.net_production_rates                       # kmol/m^3/s
    ubar = ph.partial_molar_int_energies              # J/kmol
    denom = ph.density * ph.cv_mass                   # J/(m^3 K)
    contrib = -(ubar * w) / denom                     # K/s, 종별 기여
    dTdt = float(np.sum(contrib))
    print(f"\n  (1) 에너지 분해 @ t = {t_eval:.4e} s (하강 구간 중간), "
          f"T = {ph.T:.2f} K")
    print(f"      dT/dt = {dTdt:+.4e} K/s  (음수 = 냉각 중)")
    order = np.argsort(contrib)      # 가장 음수(흡열) 우선
    rows1 = []
    print(f"      {'순위':>4s} {'종':>8s} {'기여 [K/s]':>14s} {'냉각 기여%':>11s} "
          f"{'X':>12s} {'ω̇ [kmol/m³/s]':>16s}")
    cool_total = float(np.sum(contrib[contrib < 0]))
    for rank, i in enumerate(order[:6], 1):
        i = int(i)
        print(f"      {rank:>4d} {ph.species_name(i):>8s} {contrib[i]:>14.5e} "
              f"{contrib[i]/cool_total*100:>10.2f}% {ph.X[i]:>12.4e} "
              f"{w[i]:>16.5e}")
        rows1.append({"rank": rank, "species": ph.species_name(i),
                      "contribution_K_per_s": f"{contrib[i]:.8e}",
                      "percent_of_cooling": f"{contrib[i]/cool_total*100:.4f}",
                      "X": f"{ph.X[i]:.8e}",
                      "omega_dot_kmol_m3_s": f"{w[i]:.8e}",
                      "t_eval_s": f"{t_eval:.8e}", "T_eval_K": f"{ph.T:.4f}",
                      "dTdt_total_K_per_s": f"{dTdt:.8e}"})
    print(f"      총 냉각 기여 합 = {cool_total:.5e} K/s")
    io.write_table(io.TABLES / "t_overshoot_energy_split.csv", rows1,
                   io.provenance(purpose="v5 §7.2-1 T 하강 구간의 종별 에너지 기여",
                                 method="해석적 RHS: contribution_i = -u_bar_i * omega_i / (rho c_v)",
                                 condition=f"T0={T0} K, phi={phi}, P={Patm} atm, constant=V"))

    # --- (2) 결정 실험: N 화학 전면 차단 -----------------------------------
    nrx = _n_bearing_reactions(gas)
    print(f"\n  (2) 결정 실험 — N 함유 종이 관여하는 반응 {len(nrx)}개를 전면 차단")
    ts2, T2, _ = _trace_T(T0, Patm, phi, {j: 0.0 for j in nrx})
    k2 = int(np.argmax(T2))
    over_block = float(T2.max() - T2[-1])
    print(f"      [N 차단] T_max = {T2.max():.4f} K @ t = {ts2[k2]:.4e} s, "
          f"T(1 s) = {T2[-1]:.4f} K")
    print(f"               초과폭 = {over_block:+.4f} K")
    ratio = over_block / over_full if over_full != 0 else float("nan")
    print(f"\n      초과폭 {over_full:.2f} K -> {over_block:.2f} K "
          f"(비 {ratio:.4f}, 즉 {(1-ratio)*100:.1f}% 감소)")
    verdict = "NO 생성이 원인으로 확정" if ratio <= 0.10 else \
              ("NO가 지배적 기여" if ratio <= 0.5 else "NO 단독으로는 설명 안 됨")
    print(f"      판정 (기준: 사라지거나 1/10 이하): **{verdict}**")

    # --- (3) 다음 후보 확인: 초과 상태가 평형보다 **덜 해리**되어 있는가 ----
    # §7.2-1 표에서 냉각 1위가 H (생성 중, ω̇>0) 이고 H2O가 소모 중이다.
    # 즉 냉각원은 재결합이 아니라 **해리**로 보인다. 직접 확인한다:
    # T_max 상태를 정적 단열 평형으로 보내면 무엇이 늘고 줄어드는가.
    print(f"\n  (3) 다음 후보 — 초과 상태가 평형보다 '덜 해리'되어 있는가")
    g3 = make_gas(T0, Patm * ATM, phi)
    r3 = ct.IdealGasReactor(g3, energy="on", clone=True)
    n3 = ct.ReactorNet([r3]); n3.rtol, n3.atol = S.ADOPTED_RTOL, S.ADOPTED_ATOL
    n3.advance(float(ts[k]))                       # T_max 시점
    pk_ph = r3.phase
    X_peak = np.array(pk_ph.X)
    T_peak = float(pk_ph.T)
    snap = ct.Solution("gri30.yaml")
    snap.TDX = pk_ph.T, pk_ph.density, X_peak
    snap.equilibrate("UV")                          # 같은 u, v 에서 평형
    print(f"      T_max 상태 {T_peak:.2f} K 를 정적 단열 평형으로 보내면 "
          f"{snap.T:.2f} K ({snap.T - T_peak:+.2f} K)")
    print(f"      {'종':>6s} {'X(T_max)':>13s} {'X(평형)':>13s} {'Δ':>13s} "
          f"{'증가?':>6s}")
    rows3 = []
    watch = ["H", "O", "OH", "H2", "H2O", "CO", "CO2", "NO"]
    for nm in watch:
        i = snap.species_index(nm)
        d_ = snap.X[i] - X_peak[i]
        print(f"      {nm:>6s} {X_peak[i]:13.5e} {snap.X[i]:13.5e} {d_:+13.5e} "
              f"{'증가' if d_ > 0 else '감소':>6s}")
        rows3.append({"species": nm, "X_at_Tmax": f"{X_peak[i]:.8e}",
                      "X_at_equilibrium": f"{snap.X[i]:.8e}",
                      "delta": f"{d_:.8e}",
                      "T_at_Tmax_K": f"{T_peak:.4f}",
                      "T_equilibrated_K": f"{snap.T:.4f}"})
    rad_pk = sum(X_peak[snap.species_index(s)] for s in ("H", "O", "OH"))
    rad_eq = sum(snap.X[snap.species_index(s)] for s in ("H", "O", "OH"))
    print(f"      라디칼 합 (H+O+OH): {rad_pk:.5e} -> {rad_eq:.5e}  "
          f"({(rad_eq/rad_pk - 1)*100:+.1f}%)")
    print(f"      -> {'평형으로 갈수록 라디칼이 **늘어난다** = 초과 상태는 덜 해리돼 있다.' if rad_eq > rad_pk else '평형으로 갈수록 라디칼이 줄어든다 (재결합)'}")
    print(f"         흡열 해리가 진행되며 T가 내려온다. 재결합이 아니다.")
    io.write_table(io.TABLES / "t_overshoot_composition_deficit.csv", rows3,
                   io.provenance(purpose="v5 §7.2-3 T_max 상태 vs 정적 단열 평형 조성",
                                 condition=f"T0={T0} K, phi={phi}, P={Patm} atm",
                                 radical_sum_at_Tmax=f"{rad_pk:.8e}",
                                 radical_sum_at_eq=f"{rad_eq:.8e}"))

    rows2 = [{"case": "full_mech", "n_reactions_blocked": 0,
              "T_max_K": f"{T.max():.4f}", "t_Tmax_s": f"{ts[k]:.6e}",
              "T_final_K": f"{T[-1]:.4f}",
              "T_eq_UV_K": f"{eq.T:.4f}",
              "overshoot_K": f"{over_full:.4f}"},
             {"case": "N_chemistry_blocked", "n_reactions_blocked": len(nrx),
              "T_max_K": f"{T2.max():.4f}", "t_Tmax_s": f"{ts2[k2]:.6e}",
              "T_final_K": f"{T2[-1]:.4f}", "T_eq_UV_K": "n/a (구속 평형)",
              "overshoot_K": f"{over_block:.4f}"}]
    io.write_table(io.TABLES / "t_overshoot_N_ablation.csv", rows2,
                   io.provenance(purpose="v5 §7.2-2 N 화학 차단 결정 실험",
                                 condition=f"T0={T0} K, phi={phi}, P={Patm} atm, constant=V",
                                 n_N_reactions=len(nrx),
                                 overshoot_ratio=f"{ratio:.6f}",
                                 verdict=verdict))
    return {"over_full": over_full, "over_block": over_block, "ratio": ratio,
            "verdict": verdict, "n_blocked": len(nrx),
            "top_cooling": rows1[:3]}


# ==========================================================================
# v5 §7.3 — crossover 직접 계산
# ==========================================================================
def crossover_direct() -> list[dict]:
    hr("v5 §7.3  crossover 직접 계산 — k_branch vs k_term")
    gas = ct.Solution("gri30.yaml")
    j_br = None
    j_tm = []
    for j in range(gas.n_reactions):
        e = gas.reaction(j).equation.replace(" ", "")
        if e == "H+O2<=>O+OH":
            j_br = j
        sp_r = set(gas.reaction(j).reactants)
        sp_p = set(gas.reaction(j).products)
        if {"H", "O2"} <= sp_r and "HO2" in sp_p:
            j_tm.append(j)
    print(f"  분기: [{j_br}] {gas.reaction(j_br).equation} "
          f"({gas.reaction(j_br).reaction_type})")
    print(f"  종결: GRI-Mech 3.0은 이 채널을 충돌자별로 **{len(j_tm)}개 반응으로 분리**해 쓴다.")
    for j in j_tm:
        print(f"        [{j:3d}] {gas.reaction(j).equation:<28s} "
              f"{gas.reaction(j).reaction_type}")
    print("\n  주의: 삼체 반응의 `forward_rate_constants` 는 [M]을 **포함하지 않는다**")
    print("        (1200 K/1 atm에서 k_f = 6.30e9 vs 유효값 6.07e6, 비 ≈ [M]).")
    print("        따라서 유효 유사 2차 상수를 q_f/([H][O2]) 로 직접 계산한다.")
    print("  표준 crossover 판정: 분기는 라디칼을 2개 만들므로 2·k_branch = k_term.")
    print("  v5 §5의 문구(k_branch = k_term)도 함께 낸다.\n")

    def ks(T, Patm):
        """유효 유사 2차 상수 [m³/kmol/s]. 미연 화학양론 혼합물 + 미량 H."""
        g = ct.Solution("gri30.yaml")
        g.TP = T, Patm * ATM
        g.set_equivalence_ratio(1.0, "CH4", "O2:1, N2:3.76", basis="mole")
        X = g.X.copy()
        X[g.species_index("H")] = 1e-8      # 미량 H (조성·[M]에 영향 없음)
        g.TPX = T, Patm * ATM, X
        c = g.concentrations
        den = c[g.species_index("H")] * c[g.species_index("O2")]
        q = g.forward_rates_of_progress
        return float(q[j_br] / den), float(sum(q[j] for j in j_tm) / den)

    Ts = np.linspace(800.0, 2200.0, 281)   # 5 K 간격
    rows, out = [], []
    print(f"  {'P[atm]':>7s} {'T_cross (2k_b=k_t)':>19s} {'T_cross (k_b=k_t)':>18s} "
          f"{'k_b@cross':>12s} {'k_t@cross':>12s}")
    for Patm in (1.0, 10.0, 20.0, 40.0):
        kb = np.array([ks(float(T), Patm)[0] for T in Ts])
        kt = np.array([ks(float(T), Patm)[1] for T in Ts])

        def cross(fac):
            d = fac * kb - kt          # 음수 -> 종결 우세, 양수 -> 분기 우세
            s = np.nonzero(np.diff(np.sign(d)) != 0)[0]
            if s.size == 0:
                return float("nan")
            i = int(s[0])
            f = -d[i] / (d[i + 1] - d[i])
            return float(Ts[i] + f * (Ts[i + 1] - Ts[i]))

        Tc2, Tc1 = cross(2.0), cross(1.0)
        kb_c = float(np.interp(Tc2, Ts, kb)) if np.isfinite(Tc2) else float("nan")
        kt_c = float(np.interp(Tc2, Ts, kt)) if np.isfinite(Tc2) else float("nan")
        print(f"  {Patm:7.0f} {Tc2:19.1f} {Tc1:18.1f} {kb_c:12.4e} {kt_c:12.4e}")
        rows.append({"P_atm": Patm,
                     "T_cross_2kb_eq_kt_K": f"{Tc2:.2f}",
                     "T_cross_kb_eq_kt_K": f"{Tc1:.2f}",
                     "k_branch_at_cross": f"{kb_c:.8e}",
                     "k_term_at_cross": f"{kt_c:.8e}",
                     "branch_reaction": gas.reaction(j_br).equation,
                     "term_reactions": "; ".join(
                         gas.reaction(j).equation for j in j_tm)})
        out.append((Patm, Tc2, Tc1))

    # 국소 Ea 최대 온도와의 관계 (v5 §5의 판정)
    try:
        kink = io.read_table(io.TABLES / "a8_crossover_kink.csv")
        peak = {float(r["P_atm"]): float(r["T_local_Ea_peak_K"])
                for _, r in kink.iterrows()}
    except Exception:
        peak = {}
    print(f"\n  v5 §5 판정: T_cross(P) 단조 증가 + "
          f"[T_localEamax − T_cross] 가 대략 일정할 것")
    print(f"  {'P[atm]':>7s} {'T_cross':>9s} {'T_localEamax':>13s} {'차이':>9s}")
    diffs = []
    for Patm, Tc2, Tc1 in out:
        pk = peak.get(Patm, float("nan"))
        d = pk - Tc2
        diffs.append(d)
        print(f"  {Patm:7.0f} {Tc2:9.1f} {pk:13.1f} {d:9.1f}")
        for r in rows:
            if abs(r["P_atm"] - Patm) < 1e-9:
                r["T_local_Ea_peak_K"] = f"{pk:.1f}"
                r["gap_peak_minus_cross_K"] = f"{d:.1f}"
    Tcs = [x[1] for x in out]
    mono = all(b >= a for a, b in zip(Tcs, Tcs[1:]))
    dv = np.array([d for d in diffs if np.isfinite(d)])
    print(f"\n  T_cross 단조 증가: {'예' if mono else '아니오'}  "
          f"({[f'{t:.0f}' for t in Tcs]})")
    if dv.size:
        print(f"  차이(T_localEamax − T_cross): 평균 {dv.mean():.1f} K, "
              f"표준편차 {dv.std():.1f} K, 범위 [{dv.min():.1f}, {dv.max():.1f}]")
        print(f"  -> 대략 일정한가: 변동계수 {dv.std()/abs(dv.mean())*100:.1f}%")
    print(f"  1 atm의 T_cross = {Tcs[0]:.0f} K  "
          f"(v1 예상 1050–1100 K와 비교)")

    io.write_table(io.TABLES / "crossover_direct.csv", rows,
                   io.provenance(purpose="v5 §7.3 crossover 온도 직접 계산 (diagnostic)",
                                 branch=gas.reaction(j_br).equation,
                                 n_termination_reactions=len(j_tm),
                                 method="미연 화학양론 혼합물 + 미량 H 에서 q_f/([H][O2]) 로 유효 2차 상수 비교",
                                 criterion="2*k_branch = k_term (표준) 및 k_branch = k_term"))
    return rows


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.perf_counter()
    if what in ("sens", "all"):
        sensitivity_experiment()
    if what in ("tmono", "all"):
        t_nonmonotonic()
    if what in ("crossover", "all"):
        crossover_direct()
    hr(f"완료 — 총 {time.perf_counter() - t0:.1f} s")
    print(f"  실패 로그: {io.FAILURES_CSV} "
          f"({'존재' if io.FAILURES_CSV.exists() else '없음 — 실패 0건'})")

"""v6 §10 작업 묶음 — 제2 모드 결정 실험, S5 천장 측정, τ_T.

실행:
    python run_v6.py ceiling   # §0/§9.2 S5 — 단일 반응 천장 직접 측정
    python run_v6.py decisive  # §3 결정 실험 — Zeldovich 억제 기저 전수 재스캔
    python run_v6.py tauT      # §9.3 τ_T 와 τ_T/τ_r
    python run_v6.py all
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
from src.mech import make_gas

warnings.filterwarnings("ignore")

ATM = ct.one_atm
CONSTANT = "V"
DELTA_MAIN = 0.10
ZELDO_SUPPRESS = 1e-3

# v5 §7.1의 세 조건. B(20 atm)는 억제 기저에서 τ_r R² = 0.93082 < 0.95 이므로
# v6 §3-(iv)의 탐지법에 따라 결정 실험에서 제외한다 (사후 판단이 아니라
# 지시서가 지정한 규칙의 적용이다).
COND_ALL = [
    ("A_1atm",  2200.0, 1.5,  1.0),
    ("B_20atm", 2200.0, 1.5, 20.0),
    ("C_40atm", 2200.0, 0.5, 40.0),
]
COND_DECISIVE = ["A_1atm", "C_40atm"]


def hr(t: str) -> None:
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


def zeldovich_indices(gas: ct.Solution) -> list[int]:
    """확장 Zeldovich 3반응. GRI30의 표기 그대로 문자열 매칭하고 로그에 출력한다."""
    want = {"N+NO<=>N2+O", "N+O2<=>NO+O", "N+OH<=>H+NO"}
    out = [j for j in range(gas.n_reactions)
           if gas.reaction(j).equation.replace(" ", "") in want]
    assert len(out) == 3, out
    return out


# ==========================================================================
# v6 §0 / §9.2-S5 — 단일 반응의 천장을 직접 측정한다
# ==========================================================================
# v6 §0은 S = S_177 = -0.777 로 (1e-3)^(-0.777) = 214 를 계산해 관측 11과
# 대조했다. 그런데 **내 표의 λ=1e-3 행은 반응 177 단독이 아니라 Zeldovich
# 3반응 동시 억제**였다. 올바른 예측 지수는 S_177+S_178+S_179 이고, 조건 A에서
# 그 합은 약 -0.88 이므로 예측은 (1e-3)^(-0.88) = 437 — 이탈이 20배가 아니라
# 약 40배다. v6의 논거는 이 정정으로 **강해진다**.
#
# 그리고 단일 반응 177에 대한 극단 λ는 내가 아예 재지 않았다. v6가 요구한
# 비교를 정확히 하려면 그 점을 새로 측정해야 한다. 여기서 잰다.
#
# 규율 ⑥ (S5, gate):
#  (i)   실패 모드: 이탈이 λ에 대해 단조가 아니거나(수치 잡음), 포화 없이
#        계속 커지면(단순 비선형) 제2 모드 증거가 아니다
#  (ii)  독립성: S는 δ=0.1 미소 섭동, 천장은 λ=1e-3 대규모 섭동의 독립 측정
#  (iii) 구별력: "국소 선형화 오차" -> 이탈이 λ와 함께 무한정 커진다.
#        "제2 모드 천장" -> 이탈이 커지다가 **포화**하고 τ_r이 상수로 수렴한다
#  (iv)  전제: 각 λ에서 τ_r 이 단일 지수로 정의될 것. 탐지 = R² < 0.95 표기
S5_LAMBDAS = (1.0, 0.3, 0.1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4)


def ceiling_scan() -> list[dict]:
    hr("v6 §0 / §9.2-S5 — 단일 반응 및 Zeldovich 3반응의 천장 직접 측정")
    gas = ct.Solution("gri30.yaml")
    JZ = zeldovich_indices(gas)
    j177 = [j for j in JZ
            if gas.reaction(j).equation.replace(" ", "") == "N+NO<=>N2+O"][0]
    print("  확장 Zeldovich 3반응 (문자열 매칭 결과를 눈으로 확인할 것):")
    for j in JZ:
        print(f"    [{j:3d}] {gas.reaction(j).equation}")
    print(f"  단일 대상: [{j177}] {gas.reaction(j177).equation}\n")

    rows = []
    for tag, T, phi, Patm in COND_ALL:
        P = Patm * ATM
        tau0, r2_0, _ = sens.measure_tau_r(T, P, phi, CONSTANT)
        S1, _ = sens.logsens(T, P, phi, j177, DELTA_MAIN, CONSTANT)
        S2, _ = sens.logsens(T, P, phi, JZ[0], DELTA_MAIN, CONSTANT)
        S3, _ = sens.logsens(T, P, phi, JZ[1], DELTA_MAIN, CONSTANT)
        S4_, _ = sens.logsens(T, P, phi, JZ[2], DELTA_MAIN, CONSTANT)
        Ssum = S2 + S3 + S4_
        print(f"  [{tag}] T0={T:.0f} K φ={phi} P={Patm:.0f} atm  "
              f"τ_r0 = {tau0:.5e} s (R²={r2_0:.5f})")
        print(f"    S(177 단독) = {S1:+.5f},  "
              f"S 합(Zeldovich 3반응) = {Ssum:+.5f}")
        for label, targets, Suse in (("단일 177", [j177], S1),
                                     ("Zeldovich x3", JZ, Ssum)):
            print(f"\n    -- {label} (예측 지수 S = {Suse:+.5f}) --")
            print(f"       {'λ':>9s} {'τ_r [s]':>13s} {'실측 비':>10s} "
                  f"{'예측 λ^S':>12s} {'이탈배수':>9s} {'R²':>8s} {'상태':>13s}")
            prev = None
            for lam in S5_LAMBDAS:
                tl, r2l, stl = sens.measure_tau_r(
                    T, P, phi, CONSTANT, {j: lam for j in targets})
                meas = tl / tau0
                pred = lam ** Suse
                fac = pred / meas if meas > 0 else float("nan")
                print(f"       {lam:9.0e} {tl:13.5e} {meas:10.4f} "
                      f"{pred:12.4g} {fac:9.2f} {r2l:8.5f} {stl:>13s}")
                rows.append({"condition": tag, "T0_K": T, "phi": phi,
                             "P_atm": Patm, "target": label,
                             "n_targets": len(targets),
                             "S_used": f"{Suse:.6f}", "lambda": lam,
                             "tau_r_s": f"{tl:.8e}",
                             "ratio_measured": f"{meas:.6f}",
                             "ratio_predicted": f"{pred:.6e}",
                             "deviation_factor": f"{fac:.6f}",
                             "tau_r_r2": f"{r2l:.6f}", "status": stl})
                prev = meas
            # 포화 판정: 마지막 세 λ 에서 실측 비가 10% 이내로 평평한가
            last3 = [float(r["ratio_measured"]) for r in rows[-3:]]
            flat = (max(last3) - min(last3)) / np.mean(last3)
            print(f"       마지막 3개 λ의 실측 비 평탄도 = {flat*100:.2f}% "
                  f"-> {'**포화 (천장 존재)**' if flat < 0.10 else '아직 포화 안 됨'}")
            print(f"       천장값 τ_r^ceiling ≈ {float(rows[-1]['tau_r_s']):.4e} s "
                  f"({last3[-1]:.2f} × τ_r^base)")
        print()

    io.write_table(io.TABLES / "s5_ceiling_scan.csv", rows,
                   io.provenance(purpose="v6 §9.2-S5 대규모 섭동 천장 측정",
                                 note="v6 §0의 λ=1e-3 비교를 단일 반응과 3반응 각각에 대해 정확히 수행",
                                 constant=CONSTANT))
    return rows


# ==========================================================================
# v6 §3 — 결정 실험: Zeldovich 억제 기저에서 전수 재스캔
# ==========================================================================
# 규율 ⑥ (실행 전 명시):
#  (i)   실패 모드: 어떤 그룹도 Σ S ≈ −1 을 만족하지 않음 / S_global ≠ −1 /
#        억제 기저에서 τ_r 의 R² 가 0.95 아래로 떨어짐
#  (ii)  독립성: 기저 상태(Zeldovich 억제)는 **입력**, 감도 스펙트럼은 **출력**.
#        λ=1e-3 천장값과도 독립이다 (천장은 τ_r 크기, 여기서는 스펙트럼 모양)
#  (iii) 구별력: 세 가설이 서로 다른 상위 반응 집합을 예측한다 —
#        두 모드(②=삼체): 삼체·falloff 그룹 Σ S ≈ −1, 부호 반전
#        단일 모드(Zeldovich 율속): 억제 후에도 N 반응이 상위 (그러면 천장이 미설명)
#        제3의 모드: 삼체도 N도 아닌 반응이 상위 -> 이름으로 보고
#  (iv)  전제: 억제 상태에서도 τ_r 이 단일 지수로 정의될 것.
#        탐지 = R² < 0.95 면 그 조건 제외. **모드 ①이 제거되면 R² 가 오히려
#        올라갈 것으로 예상**하며, 실제로 올라가면 그 자체가 독립 증거다.
CONTROL_IDX = [31, 82, 114]   # v5 §7.1에서 쓴 대조군 (라디칼 풀 무관)


def decisive_second_mode() -> dict:
    hr("v6 §3  결정 실험 — Zeldovich 억제 기저에서 325반응 전수 재스캔")
    gas = ct.Solution("gri30.yaml")
    nR = gas.n_reactions
    JZ = zeldovich_indices(gas)
    base = {j: ZELDO_SUPPRESS for j in JZ}
    print(f"  기저: Zeldovich 3반응 {JZ} 의 multiplier = {ZELDO_SUPPRESS:.0e}")
    for j in JZ:
        print(f"    [{j:3d}] {gas.reaction(j).equation}")

    types = [gas.reaction(j).reaction_type for j in range(nR)]
    is3 = np.array([("three-body" in t) or ("falloff" in t) for t in types])
    isN = np.array([bool({s for s in (set(gas.reaction(j).reactants)
                                      | set(gas.reaction(j).products))
                          if gas.species(s).composition.get("N", 0) > 0})
                    for j in range(nR)])

    # --- 전제 (iv) 사전 검사 -------------------------------------------------
    print(f"\n  [전제 (iv) 사전 검사] 억제 기저에서 τ_r 의 R²")
    print(f"    {'조건':>9s} {'τ_r base [s]':>14s} {'R² base':>9s} "
          f"{'τ_r 억제 [s]':>14s} {'R² 억제':>9s} {'변화':>9s} {'채택':>6s}")
    usable = []
    for tag, T, phi, Patm in COND_ALL:
        P = Patm * ATM
        t0, r20, _ = sens.measure_tau_r(T, P, phi, CONSTANT)
        t1, r21, st1 = sens.measure_tau_r(T, P, phi, CONSTANT, base)
        ok = r21 > sens.TAU_R_R2_MIN
        if ok:
            usable.append((tag, T, phi, Patm, t0, r20, t1, r21))
        print(f"    {tag:>9s} {t0:14.5e} {r20:9.5f} {t1:14.5e} {r21:9.5f} "
              f"{r21-r20:+9.5f} {'예' if ok else '제외':>6s}")
    print(f"    -> 채택 {[u[0] for u in usable]} "
          f"(v6 §3-(iv)의 탐지법 적용. 사후 판단 아님)")
    print(f"    -> R² 변화: 모드 ①이 제거되면 올라갈 것으로 예상했다. "
          f"실측은 위 '변화' 열.")

    rows, summary = [], []
    for tag, T, phi, Patm, t0, r20, t1, r21 in usable:
        P = Patm * ATM
        hr(f"결정 실험 {tag}: T0={T:.0f} K, φ={phi}, P={Patm:.0f} atm")
        print(f"  τ_r: 기준 {t0:.5e} s -> 억제 {t1:.5e} s  ({t1/t0:.2f}배)")
        print(f"  R² : {r20:.5f} -> {r21:.5f}  ({r21-r20:+.5f})")

        Sg, _ = sens.global_scaling_check(T, P, phi, DELTA_MAIN, nR,
                                          CONSTANT, base)
        s1_ok = abs(Sg + 1.0) < sens.SUM_RULE_TOL
        print(f"\n  [S1 gate] 억제 기저에서 전 반응 동시 스케일 = {Sg:+.6f} "
              f"(이론 −1), |S+1| = {abs(Sg+1):.6f} -> "
              f"{'PASS' if s1_ok else 'FAIL'}")

        print(f"\n  전 {nR}개 반응 감도 재스캔 (δ = {DELTA_MAIN}, 억제 기저)...")
        tt = time.perf_counter()
        S = np.full(nR, np.nan)
        for j in range(nR):
            S[j], _ = sens.logsens(T, P, phi, j, DELTA_MAIN, CONSTANT, base)
            if (j + 1) % 80 == 0:
                el = time.perf_counter() - tt
                print(f"    {j+1:3d}/{nR}  {el:5.1f} s "
                      f"(잔여 {el/(j+1)*(nR-j-1):5.1f} s)")
        wall = time.perf_counter() - tt
        Ssum = float(np.nansum(S))
        print(f"    완료 {wall:.1f} s.  Σ_j S_j = {Ssum:+.6f}, "
              f"전역 스케일 = {Sg:+.6f}, 차 = {abs(Ssum-Sg):.6f}")

        S3g = float(np.nansum(S[is3]))
        SNg = float(np.nansum(S[isN]))
        SBg = float(np.nansum(S[~is3]))
        print(f"\n  [그룹 분해] (v6 §3의 세 가설이 갈리는 지점)")
        print(f"    삼체 + falloff ({int(is3.sum()):3d}개): {S3g:+.6f}  "
              f"({S3g/Ssum*100:6.1f}%)   <- 두 모드 가설: ≈ −1 (부호 반전)")
        print(f"    N 함유 반응    ({int(isN.sum()):3d}개): {SNg:+.6f}  "
              f"({SNg/Ssum*100:6.1f}%)   <- 단일 모드 가설: 여전히 상위")
        print(f"    이분자 (그 외) ({int((~is3).sum()):3d}개): {SBg:+.6f}  "
              f"({SBg/Ssum*100:6.1f}%)")

        order = [int(j) for j in np.argsort(-np.abs(S))[:12]]
        print(f"\n  감도 상위 12 (억제 기저):")
        print(f"    {'순위':>4s} {'idx':>4s} {'S_j':>10s} {'누적%':>8s} "
              f"{'반응식':<34s} {'반응형':>22s}")
        cum = 0.0
        for rank, j in enumerate(order, 1):
            cum += S[j]
            print(f"    {rank:>4d} {j:>4d} {S[j]:>10.5f} {cum/Ssum*100:>7.1f}% "
                  f"{gas.reaction(j).equation:<34s} {types[j]:>22s}")

        # --- 새 S4: 잡음 바닥 5σ 기준 (v6 §9.2, 앞으로 적용) ----------------
        sig = float(np.std([S[j] for j in CONTROL_IDX]))
        thr = 5.0 * sig
        print(f"\n  [S4 개정판 gate] 대조군 잡음 바닥 σ_S = {sig:.6f}, "
              f"문턱 5σ = {thr:.6f}")
        cand = [j for j in order if abs(S[j]) > thr][:5]
        print(f"    대상 {len(cand)}개 (|S_j| > 5σ 인 상위)")
        print(f"    {'idx':>4s} {'S(5%)':>10s} {'S(10%)':>10s} {'S(20%)':>10s} "
              f"{'편차':>9s} {'판정':>6s} {'반응식':<32s}")
        s4_ok = True
        for j in cand:
            Sa, _ = sens.logsens(T, P, phi, j, 0.05, CONSTANT, base)
            Sb, _ = sens.logsens(T, P, phi, j, 0.20, CONSTANT, base)
            rel = abs(Sb - Sa) / max(abs(Sa), 1e-12)
            ok = rel < sens.STEP_CONV_TOL
            s4_ok &= ok
            print(f"    {j:>4d} {Sa:>10.5f} {S[j]:>10.5f} {Sb:>10.5f} "
                  f"{rel:>9.4f} {'PASS' if ok else 'FAIL':>6s} "
                  f"{gas.reaction(j).equation:<32s}")

        # --- 정량 앵커: 삼체 재결합 특성시간과 자릿수 비교 -------------------
        anchor = _three_body_timescale(T, Patm, phi, base)
        print(f"\n  [정량 앵커] 억제 상태 τ_r = {t1:.4e} s")
        print(f"    삼체 재결합 특성시간 1/(k_H+OH+M · [M] · [H]) = "
              f"{anchor['tau_3b']:.4e} s  (완화 구간 상태에서 평가)")
        print(f"    비 = {t1/anchor['tau_3b']:.3f}  "
              f"(자릿수가 같으면 모드 ②가 삼체라는 정황 증거)")
        print(f"    참고: T={anchor['T']:.1f} K, [M]={anchor['cM']:.4e} kmol/m³, "
              f"[H]={anchor['cH']:.4e} kmol/m³, k={anchor['k']:.4e}")

        for j in range(nR):
            if np.isfinite(S[j]) and abs(S[j]) >= 1e-4:
                rows.append({"condition": tag, "T0_K": T, "phi": phi,
                             "P_atm": Patm, "base": f"Zeldovich x{ZELDO_SUPPRESS:.0e}",
                             "reaction_index": j,
                             "equation": gas.reaction(j).equation,
                             "reaction_type": types[j],
                             "is_three_body_or_falloff": bool(is3[j]),
                             "is_N_bearing": bool(isN[j]),
                             "S_j": f"{S[j]:.8f}", "delta": DELTA_MAIN,
                             "tau_r_base_s": f"{t1:.8e}",
                             "tau_r_r2": f"{r21:.6f}"})
        summary.append({
            "condition": tag, "T0_K": T, "phi": phi, "P_atm": Patm,
            "tau_r_unsuppressed_s": f"{t0:.8e}", "r2_unsuppressed": f"{r20:.6f}",
            "tau_r_suppressed_s": f"{t1:.8e}", "r2_suppressed": f"{r21:.6f}",
            "tau_ratio_suppressed_over_base": f"{t1/t0:.4f}",
            "delta_r2": f"{r21-r20:+.6f}",
            "S_global": f"{Sg:.8f}", "S1_pass": s1_ok,
            "sum_S_direct": f"{Ssum:.8f}",
            "sum_S_three_body_falloff": f"{S3g:.8f}",
            "sum_S_N_bearing": f"{SNg:.8f}",
            "sum_S_bimolecular": f"{SBg:.8f}",
            "frac_three_body": f"{S3g/Ssum:.6f}",
            "frac_N_bearing": f"{SNg/Ssum:.6f}",
            "sigma_S_control": f"{sig:.8f}", "S4_new_pass": s4_ok,
            "top1_equation": gas.reaction(order[0]).equation,
            "top1_S": f"{S[order[0]]:.6f}",
            "top1_type": types[order[0]],
            "tau_3body_anchor_s": f"{anchor['tau_3b']:.8e}",
            "tau_r_over_tau_3body": f"{t1/anchor['tau_3b']:.6f}",
            "scan_wall_s": f"{wall:.1f}"})

    io.write_table(io.TABLES / "decisive_second_mode_sensitivity.csv", rows,
                   io.provenance(purpose="v6 §3 결정 실험 — Zeldovich 억제 기저 전수 감도",
                                 base=f"Zeldovich x{ZELDO_SUPPRESS:.0e}",
                                 constant=CONSTANT))
    io.write_table(io.TABLES / "decisive_second_mode_summary.csv", summary,
                   io.provenance(purpose="v6 §3 결정 실험 요약 — 세 가설 판정",
                                 hypothesis_two_mode="삼체 그룹 Sum S ~ -1 (부호 반전)",
                                 hypothesis_single_mode="N 반응이 여전히 상위",
                                 hypothesis_third_mode="삼체도 N도 아닌 반응이 상위"))

    hr("§3 결정 실험 — 가설 판정")
    print(f"  {'조건':>9s} {'τ_r 비':>8s} {'ΔR²':>9s} {'S_global':>10s} "
          f"{'Σ S 삼체':>10s} {'Σ S N':>10s} {'상위 1위':>34s}")
    for s in summary:
        print(f"  {s['condition']:>9s} "
              f"{float(s['tau_ratio_suppressed_over_base']):8.2f} "
              f"{float(s['delta_r2']):+9.5f} {float(s['S_global']):+10.5f} "
              f"{float(s['sum_S_three_body_falloff']):+10.5f} "
              f"{float(s['sum_S_N_bearing']):+10.5f} "
              f"{s['top1_equation']:>34s}")
    return {"summary": summary, "rows": rows}


def _three_body_timescale(T: float, Patm: float, phi: float,
                          base: dict[int, float] | None) -> dict:
    """완화 구간 상태에서 1/(k_{H+OH+M}·[M]·[H]) 를 평가한다.

    OH 소멸이 H+OH+M -> H2O+M 로 진행하면 d[OH]/dt = -k[H][OH][M] 이므로
    특성시간은 1/(k[H][M]) 이다. 삼체의 forward_rate_constants 는 [M]을
    포함하지 않으므로(§7.3에서 확인) q_f/([H][OH]) 로 유효 상수를 만들어 쓴다.
    """
    import run_phase1 as rp
    d = rp._jacobian_state(T, Patm, phi, CONSTANT)
    g = make_gas(T, Patm * ATM, phi)
    if base:
        for j, lam in base.items():
            g.set_multiplier(float(lam), int(j))
    r = ct.IdealGasReactor(g, energy="on", clone=True)
    net = ct.ReactorNet([r])
    net.rtol, net.atol = settings.ADOPTED_RTOL, settings.ADOPTED_ATOL
    net.advance(d["t_eval"])
    ph = r.phase
    j3 = [j for j in range(ph.n_reactions)
          if ph.reaction(j).equation.replace(" ", "") == "H+OH+M<=>H2O+M"][0]
    cH = float(ph.concentrations[ph.species_index("H")])
    cOH = float(ph.concentrations[ph.species_index("OH")])
    cM = float(ph.density_mole)
    qf = float(ph.forward_rates_of_progress[j3])
    keff = qf / (cH * cOH)          # 유효 2차 상수 [m³/kmol/s] = k*[M]
    return {"tau_3b": 1.0 / (keff * cH), "T": float(ph.T), "cM": cM,
            "cH": cH, "k": keff, "reaction": ph.reaction(j3).equation}


# ==========================================================================
# v6 §9.3 — τ_T (T 초과분 감쇠 시간상수) 와 τ_T / τ_r
# ==========================================================================
def tau_T_study() -> list[dict]:
    hr("v6 §9.3  τ_T — T 초과분의 감쇠 시간척도 (diagnostic)")
    print("  두 모드 그림이 맞다면 T 초과분의 감쇠와 OH 잔차의 감쇠는")
    print("  **같은 느린 다양체 위**에서 일어나므로 시간척도가 일치해야 한다.")
    print("  1 근처면 두 관측량이 같은 모드를 본다는 독립 확인이고,")
    print("  크게 다르면 모드별 진폭 분배가 관측량마다 다르다는 정보다.\n")
    S = settings
    rows = []
    print(f"  {'조건':>9s} {'T_eq [K]':>10s} {'T_max [K]':>10s} {'초과 [K]':>9s} "
          f"{'τ_T [s]':>12s} {'R²(τ_T)':>9s} {'τ_r [s]':>12s} {'τ_T/τ_r':>9s}")
    for tag, T0, phi, Patm in COND_ALL:
        P = Patm * ATM
        eq = make_gas(T0, P, phi); eq.equilibrate("UV")
        g = make_gas(T0, P, phi)
        r = ct.IdealGasReactor(g, energy="on", clone=True)
        net = ct.ReactorNet([r]); net.rtol, net.atol = S.ADOPTED_RTOL, S.ADOPTED_ATOL
        ts, Ts = [0.0], [float(r.phase.T)]
        while net.time < 1.0:
            net.step()
            ts.append(net.time); Ts.append(float(r.phase.T))
        ts_a, Ts_a = np.array(ts), np.array(Ts)
        k = int(np.argmax(Ts_a))
        amp = Ts_a[k] - eq.T
        # τ_r 과 같은 규칙: 정규화 진폭 [0.2, 0.8] 구간에서 지수 회귀
        tail_t, tail_y = ts_a[k:], Ts_a[k:]
        norm = (tail_y - eq.T) / amp
        m = (norm >= 0.2) & (norm <= 0.8) & (norm > 0)
        if m.sum() < 5:
            print(f"  {tag:>9s}  회귀 구간 부족 — 건너뜀")
            continue
        s, c = np.polyfit(tail_t[m], np.log(norm[m]), 1)
        ly = np.log(norm[m]); pred = s * tail_t[m] + c
        r2 = 1 - float(np.sum((ly - pred) ** 2)) / float(np.sum((ly - ly.mean()) ** 2))
        tau_T = -1.0 / s
        tau_r, r2r, _ = sens.measure_tau_r(T0, P, phi, CONSTANT)
        print(f"  {tag:>9s} {eq.T:10.2f} {Ts_a[k]:10.2f} {amp:9.2f} "
              f"{tau_T:12.5e} {r2:9.5f} {tau_r:12.5e} {tau_T/tau_r:9.4f}")
        rows.append({"condition": tag, "T0_K": T0, "phi": phi, "P_atm": Patm,
                     "T_eq_K": f"{eq.T:.4f}", "T_max_K": f"{Ts_a[k]:.4f}",
                     "overshoot_K": f"{amp:.4f}",
                     "t_Tmax_s": f"{ts_a[k]:.8e}",
                     "tau_T_s": f"{tau_T:.8e}", "r2_tau_T": f"{r2:.6f}",
                     "tau_r_s": f"{tau_r:.8e}", "r2_tau_r": f"{r2r:.6f}",
                     "tau_T_over_tau_r": f"{tau_T/tau_r:.6f}"})
    ratios = [float(x["tau_T_over_tau_r"]) for x in rows]
    print(f"\n  τ_T/τ_r 범위 [{min(ratios):.4f}, {max(ratios):.4f}]")
    print(f"  -> {'1 근처: 두 관측량이 같은 모드를 본다' if all(0.5 < x < 2.0 for x in ratios) else '1에서 벗어남: 관측량마다 모드 진폭 분배가 다르다 (그 자체가 정보)'}")
    print(f"\n  초과의 '크기'와 '해소 속도'는 별개다 (v6 §4):")
    print(f"    크기  = 해리 지체가 정한다 (§7.2: 라디칼 합이 평형보다 23.1% 적음)")
    print(f"    속도  = 느린 모드들이 나눠 갖는다 (여기서 잰 τ_T)")
    io.write_table(io.TABLES / "tau_T_overshoot_decay.csv", rows,
                   io.provenance(purpose="v6 §9.3 T 초과분 감쇠 시간상수 (diagnostic)",
                                 method="(T - T_eq) 를 정규화 진폭 [0.2,0.8] 에서 지수 회귀 (τ_r 과 동일 규칙)",
                                 constant=CONSTANT))
    return rows


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.perf_counter()
    if what in ("ceiling", "all"):
        ceiling_scan()
    if what in ("tauT", "all"):
        tau_T_study()
    if what in ("decisive", "all"):
        decisive_second_mode()
    hr(f"완료 — 총 {time.perf_counter() - t0:.1f} s")
    print(f"  실패 로그: {io.FAILURES_CSV} "
          f"({'존재' if io.FAILURES_CSV.exists() else '없음 — 실패 0건'})")

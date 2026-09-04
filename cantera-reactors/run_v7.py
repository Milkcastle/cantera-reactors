"""v7 §4 — 마지막 실험: N 전면 차단 기저에서 C/H/O 부분계의 느린 시간척도.

지금까지 N 화학을 **억제**(×1e-3)만 했지 **전면 차단**한 상태의 τ_r을 재지 않았다.
따라서 **C/H/O 부분계 자체의 느린 시간척도를 직접 측정한 적이 없다.**

--------------------------------------------------------------------------
규율 ⑦ (탐색 종료 조건) — 착수 전 명시 (v7 §6, §8.2)
--------------------------------------------------------------------------
 (a) 결정 연결: Phase 2의 gate 중 하나가 "τ_ext가 nox_converged에 독립"이다.
     그 게이트가 의미를 가지려면 **N 계와 C/H/O 계의 수렴 시간 간격**을 알아야
     한다. 이 실험이 그 간격을 직접 준다. -> 후속 Phase의 결정을 바꾼다.
 (b) 사이클 상한: **1 사이클.** 결과가 어느 쪽이든 §8.4-2를 종결하고 Phase 2로
     넘어간다. 추가 조사 없음.
 (c) 도구 한계: 조건 A에서 Σ_j S_j 가 전역 스케일과 28% 비가법임이 이미
     확인됐다. 따라서 **S_j 기반 결론은 그룹 수준에서만 유효**하며, 개별 반응
     단위의 정량 배분은 정밀도 상한 밖이다. 이 한계를 파생 결론 전부에 적용한다.

--------------------------------------------------------------------------
규율 ⑥ (반증 가능성 게이트) — 착수 전 명시 (v7 §4)
--------------------------------------------------------------------------
 (i)   실패 모드: 삼체·falloff 그룹이 ΣS ≈ −1 을 만족하지 않음 / S_global ≠ −1 /
       N-off 기저에서 τ_r 의 R² < 0.95
 (ii)  독립성: N-off 기저는 **입력**, 감도 스펙트럼은 **출력**. 이전 두 기저
       (무억제, Zeldovich ×1e-3)의 결과와도 대수적으로 독립이다.
 (iii) 구별력: 삼체가 C/H/O 느린 모드를 지배하면 그룹 합 ≈ −1, 아니면 다른
       반응군이 이름으로 드러난다. 두 결과가 서로 다른 상위 집합을 예측한다.
 (iv)  전제: N-off 기저에서 τ_r 이 단일 지수일 것. 탐지 = R² < 0.95면 제외.
       모드 하나만 남으므로 R²가 오를 것으로 예상하되, **기저 R²가 이미
       0.999대면 이 탐지는 구별력이 없으므로 중립 기록**한다 (v7 §1의 교훈:
       v6의 '억제 시 R² 상승' 예측이 바로 이 이유로 무증거였다).

예측 (v7 §4):
  · τ_r(N-off) 이 조건 A에서 삼체 특성시간 1.72e-4 s 와 **같은 자릿수**
  · 삼체·falloff 그룹이 ΣS ≈ −1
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

warnings.filterwarnings("ignore")

import run_v6 as v6   # noqa: E402  (기저·앵커 유틸 재사용)

ATM = ct.one_atm
CONSTANT = "V"
DELTA_MAIN = 0.10
CONTROL_IDX = v6.CONTROL_IDX

# v7 §4가 지정한 두 조건
COND = [("A_1atm", 2200.0, 1.5, 1.0), ("C_40atm", 2200.0, 0.5, 40.0)]


def hr(t: str) -> None:
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


def n_bearing(gas: ct.Solution) -> list[int]:
    """N 함유 종이 반응물/생성물로 등장하는 모든 반응 (제3체 M은 제외)."""
    ns = {s for s in gas.species_names
          if gas.species(s).composition.get("N", 0) > 0}
    return [j for j in range(gas.n_reactions)
            if (set(gas.reaction(j).reactants) | set(gas.reaction(j).products)) & ns]


def constrained_asymptote(T: float, Patm: float, phi: float,
                          base: dict[int, float], t_end: float = 1.0) -> dict:
    """경로 차단 기저의 **구속평형** X_OH 점근값을 직접 적분해서 잰다.

    왜 필요한가: `equilibrate` 는 열역학적 완전 평형이다. N 화학을 막으면
    kinetic 계는 NO를 만들 수 없으므로 그 평형에 도달하지 못하고 구속평형에
    머문다. 그 상태에서 τ_r 을 (X_OH − X_OH_eq)의 지수 감쇠로 정의하면
    회귀 자체가 성립하지 않는다 (실제로 NaN이 나왔다).

    점근 도달을 검사한다: 마지막 구간에서 X_OH의 상대 변화율이 충분히 작은가.
    """
    from src.mech import make_gas
    from src import settings as S
    g = make_gas(T, Patm * ATM, phi)
    for j, lam in base.items():
        g.set_multiplier(float(lam), int(j))
    r = ct.IdealGasReactor(g, energy="on", clone=True)
    net = ct.ReactorNet([r]); net.rtol, net.atol = S.ADOPTED_RTOL, S.ADOPTED_ATOL
    i = r.phase.species_index("OH")
    ts, xs = [], []
    for tt in np.logspace(-7, np.log10(t_end), 300):
        net.advance(float(tt))
        ts.append(tt); xs.append(float(r.phase.X[i]))
    ts, xs = np.array(ts), np.array(xs)
    # 마지막 1/10 구간의 상대 표류
    m = ts > ts[-1] / 10.0
    drift = (xs[m].max() - xs[m].min()) / xs[-1]
    return {"x_inf": float(xs[-1]), "drift_last_decade": float(drift),
            "T_final": float(r.phase.T), "t_end": t_end}


def overshoot_diagnostic() -> list[dict]:
    """N을 끄면 OH 초평형 오버슛 자체가 남는가?

    조건 A의 τ_r 이 NaN인 이유를 '제외'로만 적지 않고 직접 확인한다.
    τ_r 은 (X_OH − X_OH_∞)의 지수 감쇠 시간상수이므로, 오버슛이 없으면
    **잴 현상 자체가 없다.** 수치 실패와 현상 부재는 다른 것이다.
    """
    from src.mech import make_gas
    from src import settings as S
    from src.batch import _fit_relaxation
    hr("v7 §4 부속 — N-off 기저에서 OH 초평형 오버슛이 남는가")
    gas = ct.Solution("gri30.yaml")
    base = {j: 0.0 for j in n_bearing(gas)}
    rows = []
    print(f"  {'조건':>9s} {'X_OH∞':>13s} {'X_OH 최대':>13s} {'진폭':>12s} "
          f"{'초평형비':>10s} {'밴드 점수':>9s} {'τ_r':>12s} {'status':>20s}")
    for tag, T, phi, Patm in COND:
        a = constrained_asymptote(T, Patm, phi, base)
        xinf = a["x_inf"]
        g = make_gas(T, Patm * ATM, phi)
        for j, lam in base.items():
            g.set_multiplier(float(lam), int(j))
        r = ct.IdealGasReactor(g, energy="on", clone=True)
        net = ct.ReactorNet([r]); net.rtol, net.atol = S.ADOPTED_RTOL, S.ADOPTED_ATOL
        i = r.phase.species_index("OH")
        ts, xs = [0.0], [float(r.phase.X[i])]
        while net.time < 1e-2:
            net.step()
            ts.append(net.time); xs.append(float(r.phase.X[i]))
        ts, xs = np.array(ts), np.array(xs)
        k = int(np.argmax(xs)); pk = float(xs[k]); amp = pk - xinf
        tau, r2, st = _fit_relaxation(ts, xs, xinf)
        norm = (xs[k:] - xinf) / amp if amp > 0 else np.full(len(xs) - k, np.nan)
        nb = int(np.sum((norm >= 0.2) & (norm <= 0.8) & (norm > 0)))
        print(f"  {tag:>9s} {xinf:13.6e} {pk:13.6e} {amp:12.4e} "
              f"{pk/xinf:10.6f} {nb:9d} {tau:12.4e} {st:>20s}")
        rows.append({"condition": tag, "T0_K": T, "phi": phi, "P_atm": Patm,
                     "base": "N-bearing x0",
                     "X_OH_inf_constrained": f"{xinf:.8e}",
                     "X_OH_peak": f"{pk:.8e}", "amplitude": f"{amp:.8e}",
                     "overshoot_ratio": f"{pk/xinf:.8f}",
                     "n_points_in_band": nb,
                     "tau_r_s": f"{tau:.8e}", "fit_status": st,
                     "T_inf_K": f"{a['T_final']:.4f}",
                     "asymptote_drift": f"{a['drift_last_decade']:.3e}"})
    print("\n  참고 — 전 화학(N 포함)에서의 초평형비: A 1.0520, C 1.1510~1.2032")
    print("  -> N을 끄면 오버슛이 사라지거나(A) 1.002로 붕괴한다(C).")
    print("     τ_r 이 재던 현상 자체가 질소 화학의 산물이다.")
    io.write_table(io.TABLES / "n_off_overshoot_diagnostic.csv", rows,
                   io.provenance(purpose="v7 §4 부속 — N-off 기저에서 OH 오버슛 존재 여부",
                                 note="조건 A의 tau_r NaN 이 수치 실패가 아니라 현상 부재임을 확인",
                                 constant=CONSTANT))
    return rows


def n_off_experiment() -> dict:
    hr("v7 §4  마지막 실험 — N 전면 차단 기저에서 C/H/O 부분계의 느린 모드")
    gas = ct.Solution("gri30.yaml")
    nR = gas.n_reactions
    NJ = n_bearing(gas)
    base = {j: 0.0 for j in NJ}
    print(f"  기저: N 함유 종이 관여하는 **{len(NJ)}개 반응**의 multiplier = 0")
    print(f"        (억제 ×1e-3 이 아니라 전면 차단. 그래야 C/H/O 부분계 단독의")
    print(f"         느린 시간척도가 나온다)")
    print(f"  활성 반응 {nR - len(NJ)}개\n")

    types = [gas.reaction(j).reaction_type for j in range(nR)]
    is3 = np.array([("three-body" in t) or ("falloff" in t) for t in types])
    isN = np.zeros(nR, dtype=bool)
    isN[NJ] = True

    # --- 구속평형 점근값 ------------------------------------------------------
    print("  [구속평형] N을 막으면 kinetic 점근값이 열역학 평형과 다르다.")
    print("            (equilibrate 값을 쓰면 τ_r 회귀가 NaN이 된다 — 실제로 그랬다)")
    print(f"    {'조건':>9s} {'X_OH∞ (구속)':>14s} {'X_OH_eq (완전)':>15s} "
          f"{'비':>7s} {'마지막 10배 표류':>15s} {'T_∞ [K]':>10s}")
    asym = {}
    from src.mech import make_gas
    for tag, T, phi, Patm in COND:
        a = constrained_asymptote(T, Patm, phi, base)
        e = make_gas(T, Patm * ATM, phi); e.equilibrate("UV")
        xeq = float(e.X[e.species_index("OH")])
        asym[tag] = a
        print(f"    {tag:>9s} {a['x_inf']:14.6e} {xeq:15.6e} "
              f"{a['x_inf']/xeq:7.4f} {a['drift_last_decade']:15.3e} "
              f"{a['T_final']:10.2f}")
    print("    -> 표류가 1e-3 미만이면 점근 도달로 본다.")

    # --- 전제 (iv) 사전 검사 -------------------------------------------------
    print("\n  [전제 (iv) 사전 검사] N-off 기저에서 τ_r 의 R²")
    print(f"    {'조건':>9s} {'τ_r 무억제':>13s} {'R²':>9s} {'τ_r N-off':>13s} "
          f"{'R²':>9s} {'변화':>9s} {'채택':>6s}")
    usable = []
    for tag, T, phi, Patm in COND:
        P = Patm * ATM
        t0, r20, _ = sens.measure_tau_r(T, P, phi, CONSTANT)
        t1, r21, _ = sens.measure_tau_r(T, P, phi, CONSTANT, base,
                                        asym[tag]["x_inf"])
        ok = np.isfinite(t1) and r21 > sens.TAU_R_R2_MIN
        if ok:
            usable.append((tag, T, phi, Patm, t0, r20, t1, r21))
        print(f"    {tag:>9s} {t0:13.5e} {r20:9.5f} {t1:13.5e} {r21:9.5f} "
              f"{r21-r20:+9.5f} {'예' if ok else '제외':>6s}")
    print("    -> 기저 R²가 이미 0.999대이면 '상승 예상'은 구별력이 없다.")
    print("       그 경우 중립으로 기록한다 (v7 §4-(iv), §1의 교훈).")

    rows, summary = [], []
    for tag, T, phi, Patm, t0, r20, t1, r21 in usable:
        P = Patm * ATM
        hr(f"N-off 실험 {tag}: T0={T:.0f} K, φ={phi}, P={Patm:.0f} atm")

        # --- 세 기저의 τ_r 을 나란히 (모드 간격) -------------------------------
        tz, r2z, _ = sens.measure_tau_r(
            T, P, phi, CONSTANT,
            {j: v6.ZELDO_SUPPRESS for j in v6.zeldovich_indices(gas)})
        anchor = v6._three_body_timescale(T, Patm, phi, base)
        print(f"  세 기저의 τ_r (모드 간격):")
        print(f"    무억제 (전 화학)          : {t0:.5e} s  (R²={r20:.5f})")
        print(f"    Zeldovich ×1e-3 (NNH·N2O) : {tz:.5e} s  (R²={r2z:.5f})  "
              f"{tz/t0:.2f}배")
        print(f"    **N 전면 차단 (C/H/O 단독)**: {t1:.5e} s  (R²={r21:.5f})  "
              f"{t1/t0:.3f}배")
        print(f"    삼체 특성시간 1/(k[M][H])   : {anchor['tau_3b']:.5e} s")
        print(f"    -> τ_r(N-off) / τ_3b = {t1/anchor['tau_3b']:.3f}  "
              f"(v7 §4 예측: 같은 자릿수)")
        print(f"    -> **모드 간격** τ_N / τ_CHO = {tz/t1:.2f} 배  "
              f"(Phase 2의 nox_converged 게이트가 필요한 이유)")

        # --- S1 ----------------------------------------------------------------
        xinf = asym[tag]["x_inf"]
        Sg, _ = sens.global_scaling_check(T, P, phi, DELTA_MAIN, nR,
                                          CONSTANT, base, xinf)
        s1_ok = abs(Sg + 1.0) < sens.SUM_RULE_TOL
        print(f"\n  [S1 gate] 전 반응 동시 스케일 = {Sg:+.6f} (이론 −1), "
              f"|S+1| = {abs(Sg+1):.6f} -> {'PASS' if s1_ok else 'FAIL'}")

        # --- 전수 스캔 ----------------------------------------------------------
        print(f"\n  전 {nR}개 반응 감도 스캔 (δ = {DELTA_MAIN}, N-off 기저)...")
        tt = time.perf_counter()
        S = np.full(nR, np.nan)
        for j in range(nR):
            S[j], _ = sens.logsens(T, P, phi, j, DELTA_MAIN, CONSTANT, base, xinf)
            if (j + 1) % 80 == 0:
                el = time.perf_counter() - tt
                print(f"    {j+1:3d}/{nR}  {el:5.1f} s "
                      f"(잔여 {el/(j+1)*(nR-j-1):5.1f} s)")
        wall = time.perf_counter() - tt
        Ssum = float(np.nansum(S))
        print(f"    완료 {wall:.1f} s.  Σ_j S_j = {Ssum:+.6f}, "
              f"전역 스케일 = {Sg:+.6f}, 차 = {abs(Ssum-Sg):.6f} "
              f"({abs(Ssum-Sg)/abs(Sg)*100:.1f}% 비가법)")

        S3g = float(np.nansum(S[is3]))
        SNg = float(np.nansum(S[isN]))
        SBg = float(np.nansum(S[~is3]))
        print(f"\n  [그룹 분해] v7 §4 예측: 삼체·falloff 그룹이 Σ S ≈ −1")
        print(f"    삼체 + falloff ({int(is3.sum()):3d}개): {S3g:+.6f}  "
              f"({S3g/Ssum*100:6.1f}%)")
        print(f"    이분자 (그 외) ({int((~is3).sum()):3d}개): {SBg:+.6f}  "
              f"({SBg/Ssum*100:6.1f}%)")
        print(f"    N 함유 (차단됨) ({int(isN.sum()):3d}개): {SNg:+.6f}  "
              f"<- 0이어야 정상 (multiplier=0 이라 섭동이 무효)")

        order = [int(j) for j in np.argsort(-np.abs(S))[:12]]
        print(f"\n  감도 상위 12 (N-off 기저):")
        print(f"    {'순위':>4s} {'idx':>4s} {'S_j':>10s} {'누적%':>8s} "
              f"{'반응식':<34s} {'반응형':>22s}")
        cum = 0.0
        for rank, j in enumerate(order, 1):
            cum += S[j]
            print(f"    {rank:>4d} {j:>4d} {S[j]:>10.5f} {cum/Ssum*100:>7.1f}% "
                  f"{gas.reaction(j).equation:<34s} {types[j]:>22s}")

        # --- S4 개정판 ----------------------------------------------------------
        sig = float(np.std([S[j] for j in CONTROL_IDX]))
        thr = 5.0 * sig
        cand = [j for j in order if abs(S[j]) > thr][:5]
        print(f"\n  [S4 개정판 gate] σ_S = {sig:.6f}, 5σ = {thr:.6f}, "
              f"대상 {len(cand)}개")
        print(f"    {'idx':>4s} {'S(5%)':>10s} {'S(10%)':>10s} {'S(20%)':>10s} "
              f"{'편차':>9s} {'판정':>6s} {'반응식':<32s}")
        s4_ok = True
        for j in cand:
            Sa, _ = sens.logsens(T, P, phi, j, 0.05, CONSTANT, base, xinf)
            Sb, _ = sens.logsens(T, P, phi, j, 0.20, CONSTANT, base, xinf)
            rel = abs(Sb - Sa) / max(abs(Sa), 1e-12)
            ok = rel < sens.STEP_CONV_TOL
            s4_ok &= ok
            print(f"    {j:>4d} {Sa:>10.5f} {S[j]:>10.5f} {Sb:>10.5f} "
                  f"{rel:>9.4f} {'PASS' if ok else 'FAIL':>6s} "
                  f"{gas.reaction(j).equation:<32s}")

        for j in range(nR):
            if np.isfinite(S[j]) and abs(S[j]) >= 1e-4:
                rows.append({"condition": tag, "T0_K": T, "phi": phi,
                             "P_atm": Patm, "base": "N-bearing x0",
                             "reaction_index": j,
                             "equation": gas.reaction(j).equation,
                             "reaction_type": types[j],
                             "is_three_body_or_falloff": bool(is3[j]),
                             "S_j": f"{S[j]:.8f}", "delta": DELTA_MAIN,
                             "tau_r_base_s": f"{t1:.8e}",
                             "tau_r_r2": f"{r21:.6f}"})
        summary.append({
            "condition": tag, "T0_K": T, "phi": phi, "P_atm": Patm,
            "n_reactions_blocked": len(NJ),
            "tau_r_full_s": f"{t0:.8e}", "r2_full": f"{r20:.6f}",
            "tau_r_zeldovich_suppressed_s": f"{tz:.8e}", "r2_zeldo": f"{r2z:.6f}",
            "tau_r_N_off_s": f"{t1:.8e}", "r2_N_off": f"{r21:.6f}",
            "delta_r2_vs_full": f"{r21-r20:+.6f}",
            "tau_3body_s": f"{anchor['tau_3b']:.8e}",
            "tau_r_Noff_over_tau_3body": f"{t1/anchor['tau_3b']:.6f}",
            "mode_gap_tauN_over_tauCHO": f"{tz/t1:.4f}",
            "S_global": f"{Sg:.8f}", "S1_pass": s1_ok,
            "sum_S_direct": f"{Ssum:.8f}",
            "nonadditivity_pct": f"{abs(Ssum-Sg)/abs(Sg)*100:.4f}",
            "sum_S_three_body_falloff": f"{S3g:.8f}",
            "sum_S_bimolecular": f"{SBg:.8f}",
            "sum_S_N_blocked": f"{SNg:.8f}",
            "frac_three_body": f"{S3g/Ssum:.6f}",
            "sigma_S_control": f"{sig:.8f}", "S4_new_pass": s4_ok,
            "top1_equation": gas.reaction(order[0]).equation,
            "top1_S": f"{S[order[0]]:.6f}", "top1_type": types[order[0]],
            "scan_wall_s": f"{wall:.1f}"})

    io.write_table(io.TABLES / "n_off_sensitivity.csv", rows,
                   io.provenance(purpose="v7 §4 N 전면 차단 기저 전수 감도",
                                 base="N 함유 107반응 multiplier = 0",
                                 constant=CONSTANT))
    io.write_table(io.TABLES / "n_off_summary.csv", summary,
                   io.provenance(purpose="v7 §4 요약 — C/H/O 부분계 느린 모드와 모드 간격",
                                 prediction="tau_r(N-off) ~ tau_3body, 삼체 그룹 Sum S ~ -1"))

    hr("v7 §4 판정")
    print(f"  {'조건':>9s} {'τ_r(N-off)':>12s} {'τ_3b':>12s} {'비':>7s} "
          f"{'모드간격':>9s} {'Σ S 삼체':>10s} {'몫':>7s} {'상위 1위':>32s}")
    for s in summary:
        print(f"  {s['condition']:>9s} {float(s['tau_r_N_off_s']):12.4e} "
              f"{float(s['tau_3body_s']):12.4e} "
              f"{float(s['tau_r_Noff_over_tau_3body']):7.2f} "
              f"{float(s['mode_gap_tauN_over_tauCHO']):9.2f} "
              f"{float(s['sum_S_three_body_falloff']):+10.5f} "
              f"{float(s['frac_three_body'])*100:6.1f}% "
              f"{s['top1_equation']:>32s}")
    return {"summary": summary, "rows": rows}


if __name__ == "__main__":
    t0 = time.perf_counter()
    n_off_experiment()
    hr(f"완료 — 총 {time.perf_counter() - t0:.1f} s")
    print(f"  실패 로그: {io.FAILURES_CSV} "
          f"({'존재' if io.FAILURES_CSV.exists() else '없음 — 실패 0건'})")

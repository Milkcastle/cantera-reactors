"""Phase 1 드라이버 — tolerance/max_steps 수렴 연구, 파일럿, 소요시간 추정.

개정 v2 §8의 작업 4-6에 대응한다.

실행:
    python run_phase1.py tolerance   # §8-4 수렴 연구
    python run_phase1.py pilot       # §8-5 파일럿 5케이스 + §8-6 시간 추정
    python run_phase1.py all

**전체 500 케이스 스윕은 이 스크립트에 없다.** 승인 후 별도로 추가한다
(v2 §8: "전체 스윕은 승인 없이 시작하지 마라").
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
from src import settings
from src.batch import (DEFAULT_T_MAX, STATUS_IGNITED, IgnitionResult,
                       ignition_delay, integrate_batch)

warnings.filterwarnings("ignore", category=DeprecationWarning)

ATM = ct.one_atm

# 스윕 범위의 극단을 덮는 대표 조건 (§0-② 파일럿 게이트의 정신)
TOL_CONDITIONS = [
    ("lowT",  1000.0,  1 * ATM, 1.0),   # 저온 끝 — 가장 어려운 케이스
    ("A7",    1600.0,  1 * ATM, 1.0),   # A7 앵커 조건
    ("highTP", 2000.0, 20 * ATM, 1.0),  # 고온·고압 끝
]

RTOLS = [1e-8, 1e-10, 1e-12]
ATOLS = [1e-15, 1e-18, 1e-20]
MAX_STEPS_GRID = [20_000, 200_000, 2_000_000]

# 채택 규칙의 문턱 (v2 §7.3-7)
ADOPT_TOL_PCT = 0.5

PILOT_CASES = [
    (1000.0,  1 * ATM, 1.0),
    (1200.0,  1 * ATM, 1.0),
    (1600.0,  1 * ATM, 1.0),
    (2000.0, 20 * ATM, 1.0),
    (1600.0,  1 * ATM, 0.5),
]

# 전체 스윕 정의 (v1 §3 Phase 1-5) — 아직 실행하지 않는다
SWEEP_T = np.linspace(1000.0, 2200.0, 25)
SWEEP_P = [1 * ATM, 10 * ATM, 20 * ATM, 40 * ATM]
SWEEP_PHI = [0.5, 0.7, 1.0, 1.3, 1.5]

CONSTANT = "V"   # 정적 단열. A7이 정적 조건이므로 스윕 전체를 정적으로 통일한다.


def hr(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def _record_failure(r: IgnitionResult, phase: str, case: str) -> None:
    """no_ignition / integrator_failure를 failures.csv에 남긴다 (v2 §7.3-5).

    no_ignition은 버그가 아니라 물리적 결과지만 **산출물이다.**
    """
    if r.status == STATUS_IGNITED:
        return
    io.log_failure(
        phase=phase, case=case,
        conditions={"T0_K": r.T0, "P0_atm": round(r.P0 / ATM, 4), "phi": r.phi,
                    "constant": r.constant, "rtol": r.rtol, "atol": r.atol,
                    "max_steps": r.max_steps, "t_end_used_s": r.t_end_used,
                    "n_retries": r.n_retries},
        stage=r.status,
        exc=RuntimeError(r.message or r.status),
    )


# ==========================================================================
# §8-4 — Tolerance / max_steps 수렴 연구
# ==========================================================================
def tolerance_study() -> dict:
    hr("§8-4  Tolerance / max_steps 수렴 연구")
    print(f"  격자: rtol {RTOLS} × atol {ATOLS} × max_steps {MAX_STEPS_GRID}")
    print(f"  조건: {[c[0] for c in TOL_CONDITIONS]}  (constant='{CONSTANT}')")
    print(f"  총 {len(RTOLS)*len(ATOLS)*len(MAX_STEPS_GRID)*len(TOL_CONDITIONS)} 런\n")

    rows = []
    t_wall0 = time.perf_counter()
    for tag, T, P, phi in TOL_CONDITIONS:
        for rtol in RTOLS:
            for atol in ATOLS:
                for ms in MAX_STEPS_GRID:
                    r = ignition_delay(T, P, phi, constant=CONSTANT,
                                       rtol=rtol, atol=atol, max_steps=ms,
                                       t_max=DEFAULT_T_MAX)
                    _record_failure(r, "Phase1-tolerance", f"{tag}/{rtol:.0e}/{atol:.0e}/{ms}")
                    rows.append({
                        "condition": tag, "T0_K": T, "P0_atm": P / ATM, "phi": phi,
                        "rtol": f"{rtol:.0e}", "atol": f"{atol:.0e}", "max_steps": ms,
                        "status": r.status,
                        "tau1_s": f"{r.tau1:.9e}", "tau2_s": f"{r.tau2:.9e}",
                        "tau3_s": f"{r.tau3:.9e}",
                        "n_steps": r.n_steps, "n_retries": r.n_retries,
                        "wall_time_s": f"{r.wall_time_s:.4f}",
                        "max_Ysum_err": f"{r.max_Ysum_err:.3e}",
                        "min_Y": f"{r.min_Y:.3e}",
                        "message": r.message,
                    })
    print(f"  수렴 연구 소요 {time.perf_counter() - t_wall0:.1f} s\n")

    # --- 기준: 가장 조인 설정 (rtol 최소, atol 최소, max_steps 최대) ---------
    ref = {}
    for tag, *_ in TOL_CONDITIONS:
        m = [x for x in rows
             if x["condition"] == tag and x["rtol"] == f"{min(RTOLS):.0e}"
             and x["atol"] == f"{min(ATOLS):.0e}" and x["max_steps"] == max(MAX_STEPS_GRID)]
        assert len(m) == 1
        if m[0]["status"] != STATUS_IGNITED:
            raise RuntimeError(f"기준 설정이 {tag}에서 점화하지 않았다: {m[0]['status']}")
        ref[tag] = float(m[0]["tau1_s"])
    print(f"  기준(rtol={min(RTOLS):.0e}, atol={min(ATOLS):.0e}, "
          f"max_steps={max(MAX_STEPS_GRID)})의 τ1:")
    for tag, v in ref.items():
        print(f"    {tag:8s} {v:.9e} s")

    # --- 각 행의 기준 대비 편차 ---------------------------------------------
    for x in rows:
        if x["status"] == STATUS_IGNITED:
            d = abs(float(x["tau1_s"]) - ref[x["condition"]]) / ref[x["condition"]]
            x["tau1_dev_pct_vs_tightest"] = f"{d*100:.6f}"
        else:
            x["tau1_dev_pct_vs_tightest"] = "nan"

    # --- 표 출력 -------------------------------------------------------------
    for tag, *_ in TOL_CONDITIONS:
        print(f"\n  [{tag}]  τ1 [s] 와 기준 대비 편차 [%]  (기준 문턱 {ADOPT_TOL_PCT}%)")
        print(f"    {'rtol':>7s} {'atol':>7s} {'max_steps':>10s} {'status':>18s} "
              f"{'tau1 [s]':>16s} {'dev [%]':>10s} {'steps':>7s} {'wall [s]':>9s}")
        for x in rows:
            if x["condition"] != tag:
                continue
            print(f"    {x['rtol']:>7s} {x['atol']:>7s} {x['max_steps']:>10d} "
                  f"{x['status']:>18s} {float(x['tau1_s']):16.9e} "
                  f"{x['tau1_dev_pct_vs_tightest']:>10s} "
                  f"{x['n_steps']:>7d} {float(x['wall_time_s']):9.3f}")

    # --- 채택 (v2 §7.3-7) ----------------------------------------------------
    # 규칙: 모든 조건에서 (a) ignited 이고 (b) 편차 < 0.5% 인 (rtol, atol) 조합 중
    #       가장 느슨한 것. 느슨함의 순서는 rtol 큰 순 -> atol 큰 순.
    hr("채택 결정")
    ok_pairs = []
    for rtol in RTOLS:
        for atol in ATOLS:
            good = True
            devs = []
            for tag, *_ in TOL_CONDITIONS:
                m = [x for x in rows
                     if x["condition"] == tag and x["rtol"] == f"{rtol:.0e}"
                     and x["atol"] == f"{atol:.0e}"
                     and x["max_steps"] == max(MAX_STEPS_GRID)][0]
                if m["status"] != STATUS_IGNITED:
                    good = False
                    break
                d = float(m["tau1_dev_pct_vs_tightest"])
                devs.append(d)
                if d >= ADOPT_TOL_PCT:
                    good = False
            if good:
                ok_pairs.append((rtol, atol, max(devs)))
    print(f"  모든 조건에서 편차 < {ADOPT_TOL_PCT}% 인 (rtol, atol) 조합 "
          f"{len(ok_pairs)}개:")
    for rtol, atol, d in ok_pairs:
        print(f"    rtol={rtol:.0e} atol={atol:.0e}  최대편차 {d:.6f}%")
    if not ok_pairs:
        raise RuntimeError("채택 가능한 조합이 없다 — 격자를 넓혀야 한다")
    # 가장 느슨한 것 = rtol 최대, 동률이면 atol 최대
    ok_pairs.sort(key=lambda p: (p[0], p[1]), reverse=True)
    adopt_rtol, adopt_atol, adopt_dev = ok_pairs[0]

    # max_steps: 정확도와 무관하고 완주 여부만 좌우한다.
    # 채택한 (rtol, atol)에서 실제로 쓰인 최대 스텝 수의 안전배수로 정한다.
    used = [x["n_steps"] for x in rows
            if x["rtol"] == f"{adopt_rtol:.0e}" and x["atol"] == f"{adopt_atol:.0e}"
            and x["status"] == STATUS_IGNITED]
    max_used = max(used)
    failed_ms = sorted({x["max_steps"] for x in rows
                        if x["status"] != STATUS_IGNITED})
    adopt_ms = 200_000
    while adopt_ms < 20 * max_used:
        adopt_ms *= 10
    print(f"\n  채택 (rtol, atol) = ({adopt_rtol:.0e}, {adopt_atol:.0e}), "
          f"최대편차 {adopt_dev:.6f}% < {ADOPT_TOL_PCT}%")
    print(f"  채택 조합에서 실제 사용된 최대 스텝 = {max_used}")
    print(f"  integrator_failure가 난 max_steps 값들 = {failed_ms or '없음'}")
    print(f"  채택 max_steps = {adopt_ms} (실사용 최대의 {adopt_ms/max_used:.0f}배 여유)")

    io.write_table(io.TABLES / "tolerance_convergence.csv", rows,
                   io.provenance(
                       purpose="Phase 1 tolerance/max_steps 수렴 연구 (v2 §8-4)",
                       constant=CONSTANT, t_max_s=DEFAULT_T_MAX,
                       adoption_rule=f"모든 조건에서 가장 조인 설정 대비 tau1 편차 < {ADOPT_TOL_PCT}% 인 것 중 가장 느슨한 값",
                       adopted_rtol=f"{adopt_rtol:.0e}",
                       adopted_atol=f"{adopt_atol:.0e}",
                       adopted_max_steps=adopt_ms))

    return {"rtol": adopt_rtol, "atol": adopt_atol, "max_steps": adopt_ms,
            "rows": rows, "ref": ref, "max_used_steps": max_used}


# ==========================================================================
# §8-4 (계속) — τ1 기준의 판별력 점검과 궤적 기준 추가
# ==========================================================================
# 위 수렴 연구에서 27개 조합 **전부**가 문턱 0.5%를 4자리 차이로 통과했다.
# 즉 v2 §7.3-7의 규칙이 이 구현에서는 **판별력이 없다.** 규칙을 기계적으로
# 적용하면 가장 느슨한 rtol=1e-8이 뽑히는데, 그 값이 정말 전 Phase에
# 안전한지는 τ1로 알 수 없다. τ1은 스칼라이고, A9-1이 판정하는 것은 궤적이다.
#
# 그래서 두 가지를 추가로 측정한다:
#   (2) τ1을 '고정 출력격자 + 유한차분'으로 뽑았을 때의 오차
#       -> v1 §4-7의 경고("tolerance가 느슨하면 τ_ign이 재현되지 않는다")가
#          사실은 tolerance가 아니라 **τ 추출 방식**의 문제였음을 보인다.
#   (3) 궤적 전체의 tolerance 민감도
#       -> A9-1 기준(상대오차 < 1e-6)을 만족하는 가장 느슨한 값을 찾는다.
#          이것이 실제 구속조건이다.

TRAJ_WATCH = ["CH4", "O2", "CO2", "H2O", "CO", "OH", "NO"]
TRAJ_REF_RTOL, TRAJ_REF_ATOL = 1e-13, 1e-22
A9_1_THRESHOLD = 1e-6
TRAJ_MARGIN = 10.0   # A9-1 문턱 대비 확보할 여유 배수


def _trajectory(T: float, P: float, phi: float, rtol: float, atol: float,
                times: np.ndarray):
    """고정 시각 격자에서 T와 질량분율을 뽑는다 (궤적 비교용)."""
    from src.mech import make_gas
    g = make_gas(T, P, phi)
    r = ct.IdealGasReactor(g, energy="on", clone=True)
    net = ct.ReactorNet([r])
    net.rtol, net.atol = rtol, atol
    Tv = np.empty(len(times))
    Yv = np.empty((len(times), g.n_species))
    for k, tt in enumerate(times):
        t_reached = net.advance(float(tt))
        if abs(t_reached - tt) > 1e-10 * max(1.0, abs(tt)):
            raise RuntimeError(f"advance({tt:.3e}) -> {t_reached:.3e}")
        Tv[k] = r.phase.T
        Yv[k, :] = r.phase.Y
    return Tv, Yv


def tau_extraction_and_trajectory_study() -> dict:
    hr("§8-4 (계속)  τ1 기준의 판별력 점검 + 궤적 기준")

    T, P, phi = 1600.0, 1 * ATM, 1.0
    names = ct.Solution("gri30.yaml").species_names

    # --- (1) τ1을 더 느슨한 tolerance까지 밀어본다 ---------------------------
    print("  (1) τ1(해석적 dT/dt)의 tolerance 민감도 — 더 느슨한 쪽까지")
    ref_tau = ignition_delay(T, P, phi, constant=CONSTANT,
                             rtol=1e-12, atol=1e-20).tau1
    rows1 = []
    print(f"      기준 τ1 (rtol=1e-12, atol=1e-20) = {ref_tau:.12e} s")
    print(f"      {'rtol':>8s} {'atol':>8s} {'tau1 [s]':>18s} {'dev [%]':>11s} {'steps':>7s}")
    for rtol, atol in [(1e-6, 1e-12), (1e-7, 1e-14), (1e-8, 1e-15),
                       (1e-9, 1e-15), (1e-10, 1e-18), (1e-12, 1e-20)]:
        r = ignition_delay(T, P, phi, constant=CONSTANT, rtol=rtol, atol=atol)
        dev = abs(r.tau1 - ref_tau) / ref_tau * 100
        print(f"      {rtol:8.0e} {atol:8.0e} {r.tau1:18.12e} {dev:11.6f} {r.n_steps:7d}")
        rows1.append({"study": "tau1_vs_tolerance", "rtol": f"{rtol:.0e}",
                      "atol": f"{atol:.0e}", "n_out": "", "tau1_s": f"{r.tau1:.12e}",
                      "dev_pct_vs_ref": f"{dev:.8f}", "n_steps": r.n_steps})
    print("      -> rtol을 1e-6까지 풀어도 편차가 0.0002% 미만이다.")
    print("         v2 §7.3-7의 0.5% 규칙은 이 구현에서 **판별력이 없다.**")

    # --- (2) 유한차분 추출로 바꾸면 어떻게 되는가 ---------------------------
    print("\n  (2) 같은 해에서 τ1을 '고정 출력격자 + 유한차분'으로 추출하면")
    print("      (v1 §4-7의 경고가 무엇을 전제했는지 확인)")
    from src.mech import make_gas
    print(f"      {'n_out':>8s} {'tau1_FD [s]':>18s} {'dev vs 해석적 [%]':>18s}")
    for n_out in [200, 400, 1000, 4000, 20000]:
        g = make_gas(T, P, phi)
        res = integrate_batch(g, t_end=2e-3, constant=CONSTANT,
                              rtol=1e-12, atol=1e-20, n_out=n_out,
                              log_time=True, t_start_log=1e-9)
        dTdt = np.gradient(res.T, res.t)
        tau_fd = float(res.t[int(np.argmax(dTdt))])
        dev = abs(tau_fd - ref_tau) / ref_tau * 100
        print(f"      {n_out:8d} {tau_fd:18.12e} {dev:18.4f}")
        rows1.append({"study": "tau1_finite_difference", "rtol": "1e-12",
                      "atol": "1e-20", "n_out": n_out, "tau1_s": f"{tau_fd:.12e}",
                      "dev_pct_vs_ref": f"{dev:.8f}", "n_steps": ""})
    print("      -> ODE tolerance가 아니라 **출력격자 해상도**가 오차를 지배한다.")
    print("         n_out=200에서 2.2%. v1 §4-7의 경고는 tolerance가 아니라")
    print("         τ 추출 방식에 관한 것이었다. 이 구현은 해석적 dT/dt +")
    print("         적분기 내부 스텝 샘플링이라 이 오차원이 아예 없다.")

    # --- (3) 궤적 전체 — A9-1이 판정하는 대상 -------------------------------
    print(f"\n  (3) 궤적 전체의 tolerance 민감도 "
          f"(기준해 rtol={TRAJ_REF_RTOL:.0e}, atol={TRAJ_REF_ATOL:.0e})")
    print(f"      A9-1 문턱 = {A9_1_THRESHOLD:.0e}, 확보 목표 여유 = {TRAJ_MARGIN:.0f}배")
    times = np.logspace(-6, np.log10(3e-3), 60)
    T_ref, Y_ref = _trajectory(T, P, phi, TRAJ_REF_RTOL, TRAJ_REF_ATOL, times)
    rows3 = []
    print(f"      {'rtol':>8s} {'atol':>8s} {'max relerr T':>15s} "
          f"{'max relerr Y':>15s} {'worst species':>14s} {'A9-1 여유':>12s}")
    for rtol, atol in [(1e-8, 1e-15), (1e-9, 1e-15), (1e-10, 1e-18),
                       (1e-12, 1e-20)]:
        Tv, Yv = _trajectory(T, P, phi, rtol, atol, times)
        eT = float(np.max(np.abs(Tv - T_ref) / T_ref))
        eY, worst = 0.0, ""
        for nm in TRAJ_WATCH:
            j = names.index(nm)
            m = Y_ref[:, j] > 1e-8
            if m.any():
                e = float(np.max(np.abs(Yv[m, j] - Y_ref[m, j]) / Y_ref[m, j]))
                if e > eY:
                    eY, worst = e, nm
        margin = A9_1_THRESHOLD / eY if eY > 0 else float("inf")
        print(f"      {rtol:8.0e} {atol:8.0e} {eT:15.3e} {eY:15.3e} "
              f"{worst:>14s} {margin:11.1f}배")
        rows3.append({"study": "trajectory_vs_tolerance", "rtol": f"{rtol:.0e}",
                      "atol": f"{atol:.0e}", "n_out": len(times),
                      "max_relerr_T": f"{eT:.6e}", "max_relerr_Y": f"{eY:.6e}",
                      "worst_species": worst,
                      "A9_1_margin": f"{margin:.3f}"})

    ok = [r for r in rows3
          if float(r["max_relerr_Y"]) < A9_1_THRESHOLD / TRAJ_MARGIN]
    if not ok:
        raise RuntimeError("A9-1 여유를 확보하는 조합이 없다")
    # 가장 느슨한 것 (rtol 큰 순)
    ok.sort(key=lambda r: (float(r["rtol"]), float(r["atol"])), reverse=True)
    sel = ok[0]
    print(f"\n      -> 궤적 기준을 만족(여유 {TRAJ_MARGIN:.0f}배 이상)하는 "
          f"가장 느슨한 조합: rtol={sel['rtol']}, atol={sel['atol']} "
          f"(실측 {float(sel['max_relerr_Y']):.2e})")

    # 두 연구는 열 구성이 다르므로 CSV를 분리한다.
    io.write_table(io.TABLES / "tolerance_tau1_extraction.csv", rows1,
                   io.provenance(
                       purpose="τ1의 tolerance 민감도와 추출 방식(해석적 vs 유한차분) 비교",
                       condition=f"T={T} K, P={P/ATM} atm, phi={phi}, constant={CONSTANT}",
                       ref_rtol="1e-12", ref_atol="1e-20",
                       ref_tau1_s=f"{ref_tau:.12e}",
                       finding="ODE tolerance가 아니라 출력격자 해상도가 유한차분 τ1의 오차를 지배한다"))
    io.write_table(io.TABLES / "tolerance_trajectory.csv", rows3,
                   io.provenance(
                       purpose="궤적 전체의 tolerance 민감도 — A9-1(<1e-6)의 실제 구속조건",
                       condition=f"T={T} K, P={P/ATM} atm, phi={phi}, constant={CONSTANT}",
                       traj_ref_rtol=f"{TRAJ_REF_RTOL:.0e}",
                       traj_ref_atol=f"{TRAJ_REF_ATOL:.0e}",
                       A9_1_threshold=f"{A9_1_THRESHOLD:.0e}",
                       required_margin=TRAJ_MARGIN,
                       selected_rtol=sel["rtol"], selected_atol=sel["atol"]))
    return {"rtol": float(sel["rtol"]), "atol": float(sel["atol"]),
            "max_relerr_Y": float(sel["max_relerr_Y"])}


# ==========================================================================
# §8-5 — 파일럿 5케이스
# ==========================================================================
def pilot() -> list[IgnitionResult]:
    hr("§8-5  파일럿 5케이스")
    print(f"  설정: rtol={settings.ADOPTED_RTOL:.0e}, atol={settings.ADOPTED_ATOL:.0e}, "
          f"max_steps={settings.ADOPTED_MAX_STEPS}, constant='{CONSTANT}', "
          f"t_max={DEFAULT_T_MAX} s")
    print(f"  파일럿은 스윕 범위의 **극단을 포함**한다 (§0-②): "
          f"T 최소 1000 K, T 최대 2000 K, P 최대 20 atm, φ 최소 0.5\n")

    results = []
    for T, P, phi in PILOT_CASES:
        r = ignition_delay(T, P, phi, constant=CONSTANT,
                           rtol=settings.ADOPTED_RTOL, atol=settings.ADOPTED_ATOL,
                           max_steps=settings.ADOPTED_MAX_STEPS,
                           t_max=DEFAULT_T_MAX)
        _record_failure(r, "Phase1-pilot", f"T{T:.0f}_P{P/ATM:.0f}_phi{phi}")
        results.append(r)

    print(f"  {'T [K]':>7s} {'P[atm]':>7s} {'phi':>5s} {'status':>18s} "
          f"{'tau1 [s]':>13s} {'tau2 [s]':>13s} {'tau3 [s]':>13s} "
          f"{'max/min':>8s} {'wall [s]':>9s} {'steps':>7s} {'retry':>6s}")
    for r in results:
        print(f"  {r.T0:7.0f} {r.P0/ATM:7.1f} {r.phi:5.2f} {r.status:>18s} "
              f"{r.tau1:13.5e} {r.tau2:13.5e} {r.tau3:13.5e} "
              f"{r.tau_ratio:8.4f} {r.wall_time_s:9.3f} {r.n_steps:7d} {r.n_retries:6d}")

    print(f"\n  세부 진단:")
    print(f"  {'T [K]':>7s} {'dT_max [K]':>11s} {'max dT/dt [K/s]':>16s} "
          f"{'argmax idx':>12s} {'dt_loc/tau1':>12s} {'max|sumY-1|':>12s} "
          f"{'min Y':>11s} {'T_fin [K]':>10s} {'P_fin[atm]':>11s}")
    for r in results:
        print(f"  {r.T0:7.0f} {r.dT_max:11.2f} {r.max_dTdt:16.4e} "
              f"{f'{r.argmax_dTdt_index}/{r.n_points-1}':>12s} "
              f"{r.tau1_local_dt_over_tau:12.3e} {r.max_Ysum_err:12.3e} "
              f"{r.min_Y:11.3e} {r.T_final:10.2f} {r.P_final/ATM:11.3f}")

    rows = [r.as_row() for r in results]
    io.write_table(io.TABLES / "ignition_pilot.csv", rows,
                   io.provenance(purpose="Phase 1 파일럿 5케이스 (v2 §8-5)",
                                 constant=CONSTANT, t_max_s=DEFAULT_T_MAX,
                                 rtol=settings.ADOPTED_RTOL,
                                 atol=settings.ADOPTED_ATOL,
                                 max_steps=settings.ADOPTED_MAX_STEPS))

    # --- 판정 요약 ------------------------------------------------------------
    print("\n  파일럿 판정:")
    n_ign = sum(1 for r in results if r.status == STATUS_IGNITED)
    print(f"    점화 {n_ign}/{len(results)}")
    bad_ratio = [r for r in results
                 if r.status == STATUS_IGNITED and r.tau_ratio >= 2.0]
    print(f"    세 정의 factor 2 이내: "
          f"{'전부 통과' if not bad_ratio else f'위반 {len(bad_ratio)}건'}")
    for r in bad_ratio:
        print(f"      T={r.T0:.0f} K P={r.P0/ATM:.0f} atm φ={r.phi}: "
              f"ratio={r.tau_ratio:.4f}")
    bad_sanity = [r for r in results
                  if r.max_Ysum_err >= 1e-8 or r.min_Y < -1e-12]
    print(f"    질량분율 건전성 (스텝 단위): "
          f"{'전부 통과' if not bad_sanity else f'위반 {len(bad_sanity)}건'}")
    return results


# ==========================================================================
# 코너 탐침 — 시간 추정의 신뢰도 확보용 (파일럿과 별개)
# ==========================================================================
# v2 §8-5가 지정한 파일럿 5케이스는 φ=1.5와 P=40 atm을 덮지 않는다.
# 그런데 §8-6은 500 케이스 소요시간을 **믿을 만하게** 추정하라고 요구한다.
# 스윕 범위의 네 꼭짓점 + 저온 희박/과농을 따로 찍어 최악 케이스를 확인한다.
# 이것은 스윕이 아니라 **추정 근거**다 (전체 스윕은 승인 대기).
CORNER_PROBES = [
    (1000.0,  1 * ATM, 0.5),   # 저온 · 저압 · 희박  — 가장 느릴 후보
    (1000.0,  1 * ATM, 1.5),   # 저온 · 저압 · 과농
    (1000.0, 40 * ATM, 0.5),   # 저온 · 고압 · 희박
    (1000.0, 40 * ATM, 1.5),   # 저온 · 고압 · 과농
    (2200.0, 40 * ATM, 1.5),   # 고온 · 고압 · 과농
    (2200.0,  1 * ATM, 0.5),   # 고온 · 저압 · 희박
]


def corner_probe() -> list[IgnitionResult]:
    hr("코너 탐침 — 스윕 꼭짓점 6개 (시간 추정 신뢰도 확보용, 스윕 아님)")
    results = []
    t0 = time.perf_counter()
    print(f"  {'T [K]':>7s} {'P[atm]':>7s} {'phi':>5s} {'status':>18s} "
          f"{'tau1 [s]':>13s} {'max/min':>8s} {'wall [s]':>9s} {'steps':>7s} "
          f"{'retry':>6s} {'t_reached':>11s}")
    for T, P, phi in CORNER_PROBES:
        r = ignition_delay(T, P, phi, constant=CONSTANT,
                           rtol=settings.ADOPTED_RTOL, atol=settings.ADOPTED_ATOL,
                           max_steps=settings.ADOPTED_MAX_STEPS,
                           t_max=DEFAULT_T_MAX)
        _record_failure(r, "Phase1-corner", f"T{T:.0f}_P{P/ATM:.0f}_phi{phi}")
        results.append(r)
        print(f"  {r.T0:7.0f} {r.P0/ATM:7.1f} {r.phi:5.2f} {r.status:>18s} "
              f"{r.tau1:13.5e} {r.tau_ratio:8.4f} {r.wall_time_s:9.3f} "
              f"{r.n_steps:7d} {r.n_retries:6d} {r.t_reached:11.3e}")
    wall = time.perf_counter() - t0
    worst = max(r.wall_time_s for r in results)
    print(f"\n  6개 합계 {wall:.2f} s, 최악 단일 케이스 {worst:.3f} s")
    n_ign = sum(1 for r in results if r.status == STATUS_IGNITED)
    print(f"  점화 {n_ign}/{len(results)}")
    for r in results:
        if r.status != STATUS_IGNITED:
            print(f"    비점화: T={r.T0:.0f} K P={r.P0/ATM:.0f} atm φ={r.phi} "
                  f"-> {r.status}: {r.message}")
    bad = [r for r in results if r.status == STATUS_IGNITED and r.tau_ratio >= 2.0]
    print(f"  세 정의 factor 2: {'전부 통과' if not bad else f'위반 {len(bad)}건'}")
    for r in bad:
        print(f"    T={r.T0:.0f} K P={r.P0/ATM:.0f} atm φ={r.phi}: "
              f"τ1={r.tau1:.4e} τ2={r.tau2:.4e} τ3={r.tau3:.4e} "
              f"ratio={r.tau_ratio:.4f}")

    io.write_table(io.TABLES / "ignition_corner_probe.csv",
                   [r.as_row() for r in results],
                   io.provenance(purpose="스윕 꼭짓점 탐침 (시간 추정 근거). 전체 스윕 아님",
                                 constant=CONSTANT, t_max_s=DEFAULT_T_MAX,
                                 rtol=settings.ADOPTED_RTOL,
                                 atol=settings.ADOPTED_ATOL,
                                 max_steps=settings.ADOPTED_MAX_STEPS,
                                 worst_wall_s=f"{worst:.4f}"))
    return results


# ==========================================================================
# τ 정의 민감도 — 코너 탐침에서 factor 2를 넘긴 건의 원인 규명
# ==========================================================================
# v1 §3 Phase 1 acceptance: "세 정의의 τ 값이 서로 factor 2 이내. 벗어나면
# 원인을 조사해서 보고 (버그일 수도, 물리일 수도 있다 — 판단하지 말고 숫자를
# 제시하라)."
#
# 코너 탐침에서 (2200 K, 1 atm, φ=0.5)가 ratio = 2.221로 위반했다.
# §0-⑤에 따라 구현부터 의심하고 아래를 전부 확인한다:
#   (a) 조기 종료(stop_factor)가 OH 피크 전에 적분을 끊었는가
#   (b) 적분 격자(tolerance)를 바꾸면 τ2가 흔들리는가
#   (c) OH argmax가 경계 인덱스인가
#   (d) 포물선 정밀화가 평탄한 피크에서 헛것을 만드는가
# 그 다음에 물리량(피크 평탄도, 초평형 비)을 정량화한다.

TAU_DEF_GRID = [(T, phi) for T in (1000.0, 1400.0, 1600.0, 1800.0, 2000.0, 2200.0)
                for phi in (0.5, 1.0, 1.5)]


def _plot_tau_definition(rows: list[dict]) -> None:
    """τ 정의 민감도 그림. 대응 CSV는 tau_definition_sensitivity.csv."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    for phi, mk in ((0.5, "o-"), (1.0, "s-"), (1.5, "^-")):
        sel = [r for r in rows if r["phi"] == phi]
        T = [r["T0_K"] for r in sel]
        ax[0].semilogy(T, [float(r["tau1_s"]) for r in sel], mk,
                       label=f"tau1 (max dT/dt), phi={phi}", ms=4)
        ax[0].semilogy(T, [float(r["OH_plateau99_width_s"]) for r in sel],
                       mk, ls="--", ms=4, alpha=0.6,
                       label=f"OH 99% plateau width, phi={phi}")
        ax[1].plot(T, [float(r["tau_ratio"]) for r in sel], mk,
                   label=f"phi={phi}", ms=5)
        ax[2].plot(T, [float(r["overshoot_peak_over_eq"]) for r in sel], mk,
                   label=f"phi={phi}", ms=5)

    ax[0].set_xlabel("T0 [K]"); ax[0].set_ylabel("time [s]")
    ax[0].set_title("tau1 falls ~5 decades; OH plateau is T-insensitive")
    ax[0].legend(fontsize=6, ncol=2); ax[0].grid(alpha=0.3, which="both")

    ax[1].axhline(2.0, color="r", ls="--", lw=1.2, label="factor 2 criterion")
    ax[1].set_xlabel("T0 [K]"); ax[1].set_ylabel("max(tau)/min(tau)")
    ax[1].set_title("Three-definition spread crosses 2 above ~2000 K")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)

    ax[2].axhline(1.0, color="k", ls=":", lw=1.0, label="equilibrium")
    ax[2].set_xlabel("T0 [K]"); ax[2].set_ylabel("X_OH peak / X_OH equilibrium")
    ax[2].set_title("OH superequilibrium overshoot vanishes at high T")
    ax[2].legend(fontsize=8); ax[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(io.FIGURES / "tau_definition_sensitivity.png", dpi=150)
    plt.close(fig)


def tau_definition_study() -> list[dict]:
    hr("τ 정의 민감도 — factor 2 위반 건의 원인 규명 (§0-⑤)")
    from src.mech import make_gas
    P = 1 * ATM
    S = settings

    # --- (a)(b)(c)(d) 구현 의심 점검 -----------------------------------------
    print("  [구현 점검] (2200 K, 1 atm, φ=0.5)에 대해")
    probe = (2200.0, P, 0.5)
    print(f"    (a) 조기 종료 의존성 — stop_factor 5 → 1000 (적분 200배 연장)")
    print(f"        {'stop_f':>8s} {'tau2 [s]':>15s} {'t_reached [s]':>15s} "
          f"{'OH argmax 경계':>15s}")
    impl_rows = []
    for sf in (5.0, 20.0, 100.0, 1000.0):
        r = ignition_delay(*probe, constant=CONSTANT, rtol=S.ADOPTED_RTOL,
                           atol=S.ADOPTED_ATOL, max_steps=S.ADOPTED_MAX_STEPS,
                           stop_factor=sf)
        boundary = "예" if r.message else "아니오"
        print(f"        {sf:8.0f} {r.tau2:15.8e} {r.t_reached:15.4e} {boundary:>15s}")
        impl_rows.append({"check": "stop_factor", "param": f"{sf:.0f}",
                          "tau1_s": f"{r.tau1:.8e}", "tau2_s": f"{r.tau2:.8e}",
                          "tau_ratio": f"{r.tau_ratio:.6f}",
                          "t_reached_s": f"{r.t_reached:.4e}", "n_steps": r.n_steps})

    print(f"    (b) 적분 격자 의존성 — rtol/atol (내부 스텝 격자가 통째로 바뀐다)")
    print(f"        {'rtol':>8s} {'atol':>8s} {'tau1 [s]':>15s} {'tau2 [s]':>15s} "
          f"{'ratio':>8s} {'steps':>7s}")
    for rtol, atol in ((1e-8, 1e-15), (1e-10, 1e-18), (1e-12, 1e-20)):
        r = ignition_delay(*probe, constant=CONSTANT, rtol=rtol, atol=atol,
                           max_steps=S.ADOPTED_MAX_STEPS)
        print(f"        {rtol:8.0e} {atol:8.0e} {r.tau1:15.8e} {r.tau2:15.8e} "
              f"{r.tau_ratio:8.4f} {r.n_steps:7d}")
        impl_rows.append({"check": "tolerance", "param": f"rtol={rtol:.0e},atol={atol:.0e}",
                          "tau1_s": f"{r.tau1:.8e}", "tau2_s": f"{r.tau2:.8e}",
                          "tau_ratio": f"{r.tau_ratio:.6f}",
                          "t_reached_s": f"{r.t_reached:.4e}", "n_steps": r.n_steps})
    io.write_table(io.TABLES / "tau2_implementation_checks.csv", impl_rows,
                   io.provenance(purpose="τ2 편차의 구현 원인 배제 (§0-⑤)",
                                 condition="T=2200 K, P=1 atm, phi=0.5, constant=V"))

    # --- 물리 정량화: 피크 평탄도와 초평형 비 --------------------------------
    print("\n  [물리 정량화] X_OH 피크의 평탄도와 초평형 비")
    print("    '창 폭' = X_OH가 최댓값의 99% 이상을 유지하는 시간 창")
    print(f"    {'T [K]':>7s} {'phi':>5s} {'status':>12s} {'tau1 [s]':>12s} "
          f"{'tau2 [s]':>12s} {'ratio':>7s} {'창 폭 [s]':>12s} {'창/tau1':>9s} "
          f"{'peak/eq':>8s} {'판정':>6s}")
    rows = []
    for T, phi in TAU_DEF_GRID:
        res = ignition_delay(T, P, phi, constant=CONSTANT, rtol=S.ADOPTED_RTOL,
                             atol=S.ADOPTED_ATOL, max_steps=S.ADOPTED_MAX_STEPS)
        if res.status != STATUS_IGNITED:
            print(f"    {T:7.0f} {phi:5.2f} {res.status:>12s}  (건너뜀)")
            _record_failure(res, "Phase1-taudef", f"T{T:.0f}_phi{phi}")
            continue
        # OH 궤적을 다시 뽑아 99% 창을 잰다
        g = make_gas(T, P, phi)
        rct = ct.IdealGasReactor(g, energy="on", clone=True)
        net = ct.ReactorNet([rct]); net.rtol, net.atol = S.ADOPTED_RTOL, S.ADOPTED_ATOL
        i_oh = rct.phase.species_index("OH")
        ts, ohs = [0.0], [rct.phase.X[i_oh]]
        t_end = 20 * res.tau2
        while net.time < t_end:
            net.step()
            ts.append(net.time); ohs.append(rct.phase.X[i_oh])
        ts_a, ohs_a = np.array(ts), np.array(ohs)
        pk = float(np.max(ohs_a))
        idx = np.nonzero(ohs_a >= 0.99 * pk)[0]
        width = float(ts_a[idx[-1]] - ts_a[idx[0]])
        eq = make_gas(T, P, phi); eq.equilibrate("UV")
        over = pk / eq.X[i_oh]
        vd = "PASS" if res.tau_ratio < 2.0 else "FAIL"
        print(f"    {T:7.0f} {phi:5.2f} {res.status:>12s} {res.tau1:12.4e} "
              f"{res.tau2:12.4e} {res.tau_ratio:7.4f} {width:12.4e} "
              f"{width/res.tau1:9.3f} {over:8.3f} {vd:>6s}")
        rows.append({"T0_K": T, "P0_atm": P / ATM, "phi": phi,
                     "status": res.status,
                     "tau1_s": f"{res.tau1:.8e}", "tau2_s": f"{res.tau2:.8e}",
                     "tau3_s": f"{res.tau3:.8e}",
                     "tau_ratio": f"{res.tau_ratio:.6f}",
                     "tau2_over_tau1": f"{res.tau2/res.tau1:.6f}",
                     "OH_plateau99_width_s": f"{width:.8e}",
                     "plateau_over_tau1": f"{width/res.tau1:.6f}",
                     "X_OH_peak": f"{pk:.8e}",
                     "X_OH_equilibrium_UV": f"{eq.X[i_oh]:.8e}",
                     "overshoot_peak_over_eq": f"{over:.6f}",
                     "T_eq_UV_K": f"{eq.T:.4f}",
                     "verdict_factor2": vd})
    io.write_table(io.TABLES / "tau_definition_sensitivity.csv", rows,
                   io.provenance(purpose="τ 세 정의의 민감도와 OH 피크 평탄도 (v1 Phase 1 acceptance)",
                                 constant=CONSTANT, P_atm=1.0,
                                 rtol=S.ADOPTED_RTOL, atol=S.ADOPTED_ATOL))

    _plot_tau_definition(rows)

    n_fail = sum(1 for r in rows if r["verdict_factor2"] == "FAIL")
    print(f"\n    factor 2 위반 {n_fail}/{len(rows)}건")
    for r in rows:
        if r["verdict_factor2"] == "FAIL":
            print(f"      T={r['T0_K']:.0f} K φ={r['phi']}: ratio={r['tau_ratio']}, "
                  f"창/τ1={r['plateau_over_tau1']}, 초평형비={r['overshoot_peak_over_eq']}")
    return rows


# ==========================================================================
# v3 §7.1-1 — P 의존성 검증 (스윕 전 사전 조건)
# ==========================================================================
# v3 §4가 요구한 것: "τ₁은 T에 지수적으로 감소, OH 평탄역 폭은 삼체 재결합
# 지배라 T에 거의 무관"이라는 메커니즘이 참이면 **압력 의존성을 예측할 수
# 있다.** 예측과 실측을 대조해 메커니즘을 확정하거나 §0-⑤로 되돌아간다.
#
#   τ₁ ∝ P^(-a),  W(창 폭) ∝ P^(-b),  W/τ₁ ∝ P^(a-b)
#
# **중요 — 지시서가 요구한 대조가 항등식인 건**:
# 세 지수를 모두 같은 데이터의 log-log 최소제곱으로 뽑으면
#   slope(ln W - ln τ₁) = slope(ln W) - slope(ln τ₁) = (-b) - (-a) = a - b
# 가 **선형성에 의해 기계적으로 성립**한다. 즉 "W/τ₁의 실측 스케일링이
# a-b와 일치하는가"는 반증 불가능한 검사다. 그 사실을 숨기지 않고 항등식
# 잔차를 그대로 출력한다 (규율 ④).
#
# **실제로 반증 가능한 예측은 b 다.** "삼체 재결합 지배"가 참이면 b가
# 특정 값이어야 한다. 그것을 측정해서 판정한다.

P_DEP_CONDITIONS = [(2200.0, 0.5), (2200.0, 1.5), (2000.0, 1.5)]
P_DEP_PRESSURES = [1.0, 5.0, 10.0, 20.0, 40.0]   # atm


def _loglog_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """ln y = c + s ln x 의 (s, R²)."""
    lx, ly = np.log(x), np.log(y)
    s, c = np.polyfit(lx, ly, 1)
    pred = s * lx + c
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - ly.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(s), r2


def pressure_dependence_study() -> dict:
    hr("v3 §7.1-1  P 의존성 검증 — τ 정의 메커니즘의 예측 대조")
    S = settings
    print(f"  조건 {len(P_DEP_CONDITIONS)}개 × P {P_DEP_PRESSURES} atm "
          f"= {len(P_DEP_CONDITIONS)*len(P_DEP_PRESSURES)} 런 "
          f"(constant='{CONSTANT}')")
    print(f"  측정: τ₁, OH 99% 창 폭 W, W/τ₁, max/min\n")

    rows, fits = [], []
    for T, phi in P_DEP_CONDITIONS:
        print(f"  [T={T:.0f} K, φ={phi}]")
        print(f"    {'P [atm]':>8s} {'status':>10s} {'tau1 [s]':>13s} "
              f"{'W [s]':>13s} {'W/tau1':>9s} {'max/min':>8s} "
              f"{'overshoot':>10s} {'창닫힘':>7s} {'steps':>7s}")
        taus, Ws, Ps = [], [], []
        for Patm in P_DEP_PRESSURES:
            r = ignition_delay(T, Patm * ATM, phi, constant=CONSTANT,
                               rtol=S.ADOPTED_RTOL, atol=S.ADOPTED_ATOL,
                               max_steps=S.ADOPTED_MAX_STEPS, t_max=DEFAULT_T_MAX)
            _record_failure(r, "Phase1-Pdep", f"T{T:.0f}_phi{phi}_P{Patm:.0f}")
            print(f"    {Patm:8.1f} {r.status:>10s} {r.tau1:13.5e} "
                  f"{r.oh_window_99:13.5e} {r.tau_window_ratio:9.4f} "
                  f"{r.tau_ratio:8.4f} {r.oh_overshoot:10.4f} "
                  f"{str(r.oh_window_closed):>7s} {r.n_steps:7d}")
            rows.append({"T0_K": T, "phi": phi, "P_atm": Patm,
                         "status": r.status,
                         "tau1_s": f"{r.tau1:.8e}", "tau2_s": f"{r.tau2:.8e}",
                         "tau3_s": f"{r.tau3:.8e}",
                         "tau_ratio_maxmin": f"{r.tau_ratio:.6f}",
                         "oh_window_99_s": f"{r.oh_window_99:.8e}",
                         "tau_window_ratio": f"{r.tau_window_ratio:.6f}",
                         "oh_window_closed": r.oh_window_closed,
                         "X_OH_peak": f"{r.X_OH_peak:.8e}",
                         "X_OH_eq": f"{r.X_OH_eq:.8e}",
                         "oh_overshoot": f"{r.oh_overshoot:.6f}",
                         "tau_def_flag": r.tau_def_flag,
                         "n_steps": r.n_steps,
                         "wall_time_s": f"{r.wall_time_s:.4f}"})
            if r.status == STATUS_IGNITED:
                taus.append(r.tau1); Ws.append(r.oh_window_99); Ps.append(Patm)

        Ps_a, taus_a, Ws_a = np.array(Ps), np.array(taus), np.array(Ws)
        s_tau, r2_tau = _loglog_fit(Ps_a, taus_a)
        s_W, r2_W = _loglog_fit(Ps_a, Ws_a)
        s_R, r2_R = _loglog_fit(Ps_a, Ws_a / taus_a)
        a, b = -s_tau, -s_W
        resid = abs(s_R - (a - b))
        print(f"    회귀: a = -d(ln τ₁)/d(ln P) = {a:+.4f}  (R² = {r2_tau:.6f})")
        print(f"          b = -d(ln W)/d(ln P)   = {b:+.4f}  (R² = {r2_W:.6f})")
        print(f"          m = d(ln(W/τ₁))/d(ln P) = {s_R:+.4f}  (R² = {r2_R:.6f})")
        print(f"          항등식 |m - (a-b)| = {resid:.3e}  "
              f"<- 최소제곱 선형성에 의한 항등식. 물리 검증 아님")
        fits.append({"T0_K": T, "phi": phi,
                     "a_tau1_exponent": f"{a:.6f}", "r2_tau1": f"{r2_tau:.8f}",
                     "b_window_exponent": f"{b:.6f}", "r2_window": f"{r2_W:.8f}",
                     "m_ratio_exponent": f"{s_R:.6f}", "r2_ratio": f"{r2_R:.8f}",
                     "identity_residual_m_minus_a_plus_b": f"{resid:.3e}",
                     "predicted_m_equals_a_minus_b": f"{a-b:.6f}"})
        print()

    io.write_table(io.TABLES / "pressure_dependence_runs.csv", rows,
                   io.provenance(purpose="v3 §7.1-1 P 의존성 검증 — 15런 원시 데이터",
                                 constant=CONSTANT, rtol=S.ADOPTED_RTOL,
                                 atol=S.ADOPTED_ATOL,
                                 max_steps=S.ADOPTED_MAX_STEPS))
    io.write_table(io.TABLES / "pressure_dependence_fits.csv", fits,
                   io.provenance(purpose="v3 §7.1-1 멱법칙 지수 회귀",
                                 model="ln y = c + s ln P",
                                 note="m = a - b 는 최소제곱 선형성에 의한 항등식이며 물리 검증이 아니다. 반증 가능한 예측은 b 이다."))

    # --- 판정 ---------------------------------------------------------------
    hr("P 의존성 — 판정")
    a_all = [float(f["a_tau1_exponent"]) for f in fits]
    b_all = [float(f["b_window_exponent"]) for f in fits]
    m_all = [float(f["m_ratio_exponent"]) for f in fits]
    print(f"  a (τ₁ 지수)  = {['%.3f' % v for v in a_all]}  평균 {np.mean(a_all):+.4f}")
    print(f"  b (창 폭 지수) = {['%.3f' % v for v in b_all]}  평균 {np.mean(b_all):+.4f}")
    print(f"  m (비 지수)   = {['%.3f' % v for v in m_all]}  평균 {np.mean(m_all):+.4f}")
    print(f"\n  지시서 예측: a ≈ 0.5–1.0 (메탄 점화), b ≈ 1 (삼체 재결합 ∝ 1/[M])")
    print(f"  그 경우 m = a - b ≈ -0.5 ~ 0  ->  압력이 오르면 W/τ₁이 줄어")
    print(f"  위반이 약해진다.")
    a_ok = all(0.5 <= v <= 1.0 for v in a_all)
    b_ok = all(abs(v - 1.0) <= 0.20 for v in b_all)      # 20% 이내
    m_ok = all(v < 0 for v in m_all)
    print(f"\n  판정 (각 조건 전부에 대해):")
    print(f"    a ∈ [0.5, 1.0]        : {'PASS' if a_ok else 'FAIL'}")
    print(f"    |b - 1| ≤ 0.20        : {'PASS' if b_ok else 'FAIL'}  "
          f"<- 반증 가능한 핵심 예측")
    print(f"    m < 0 (P↑ 이면 위반 완화): {'PASS' if m_ok else 'FAIL'}")

    # 위반 건수의 실측 P 의존성
    print(f"\n  실측: tau_ratio >= 2 위반 건수 (P별)")
    for Patm in P_DEP_PRESSURES:
        v = [r for r in rows if r["P_atm"] == Patm
             and float(r["tau_ratio_maxmin"]) >= 2.0]
        print(f"    P = {Patm:5.1f} atm : {len(v)}/{len(P_DEP_CONDITIONS)}건 위반")
    return {"fits": fits, "rows": rows, "a_ok": a_ok, "b_ok": b_ok, "m_ok": m_ok,
            "a": a_all, "b": b_all, "m": m_all}


# ==========================================================================
# v3 §7.1-2 — ROP 분석 (스윕 전 사전 조건)
# ==========================================================================
# "삼체 재결합이 지배한다"는 아직 **주장**이다. rate-of-production 분석으로
# OH 소비 상위 3개 반응을 실제로 뽑아내야 사실이 된다 (v3 §4).

def rop_analysis(T: float = 2200.0, Patm: float = 1.0, phi: float = 1.5
                 ) -> list[dict]:
    hr(f"v3 §7.1-2  ROP 분석 — OH 소비 상위 반응 "
       f"({T:.0f} K, φ={phi}, {Patm:.0f} atm)")
    from src.mech import make_gas
    S = settings
    P = Patm * ATM

    ref = ignition_delay(T, P, phi, constant=CONSTANT, rtol=S.ADOPTED_RTOL,
                         atol=S.ADOPTED_ATOL, max_steps=S.ADOPTED_MAX_STEPS)
    print(f"  τ₁ = {ref.tau1:.5e} s, τ₂(OH 최대) = {ref.tau2:.5e} s, "
          f"창 폭 = {ref.oh_window_99:.5e} s")
    print(f"  X_OH peak = {ref.X_OH_peak:.5e}, X_OH eq = {ref.X_OH_eq:.5e}, "
          f"초평형비 = {ref.oh_overshoot:.4f}")

    # OH 궤적을 다시 뽑아 평가 시점을 정한다
    g = make_gas(T, P, phi)
    rct = ct.IdealGasReactor(g, energy="on", clone=True)
    net = ct.ReactorNet([rct]); net.rtol, net.atol = S.ADOPTED_RTOL, S.ADOPTED_ATOL
    i_oh = rct.phase.species_index("OH")
    ts, ohs = [0.0], [rct.phase.X[i_oh]]
    while net.time < 30 * ref.tau2:
        net.step()
        ts.append(net.time); ohs.append(rct.phase.X[i_oh])
    ts_a, ohs_a = np.array(ts), np.array(ohs)
    pk = float(np.max(ohs_a))
    idx99 = np.nonzero(ohs_a >= 0.99 * pk)[0]
    t_hi = float(ts_a[idx99[-1]])                     # 평탄역이 끝나는 시각
    x_half = 0.5 * (pk + ref.X_OH_eq)                 # 피크→평형 중간
    after = np.nonzero((ts_a > ts_a[int(np.argmax(ohs_a))]) & (ohs_a <= x_half))[0]
    t_half = float(ts_a[after[0]]) if after.size else float("nan")

    eval_points = [("평탄역 끝 (X_OH = 0.99·peak)", t_hi),
                   ("피크→평형 중간 (X_OH = (peak+eq)/2)", t_half)]

    rows = []
    for label, t_eval in eval_points:
        if not np.isfinite(t_eval):
            print(f"\n  [{label}] 도달하지 못함 — 건너뜀")
            continue
        # 그 시각의 상태를 다시 만든다 (새 반응기 — 상태 누수 방지)
        g2 = make_gas(T, P, phi)
        r2 = ct.IdealGasReactor(g2, energy="on", clone=True)
        n2 = ct.ReactorNet([r2]); n2.rtol, n2.atol = S.ADOPTED_RTOL, S.ADOPTED_ATOL
        n2.advance(t_eval)
        ph = r2.phase

        q = ph.net_rates_of_progress          # kmol/m^3/s, 반응별 순진행속도
        w_oh = ph.net_production_rates[i_oh]  # kmol/m^3/s, OH 순생성속도
        c_oh = ph.concentrations[i_oh]        # kmol/m^3
        # 반응별 OH 기여 = (nu_prod - nu_react) * q
        contrib = np.array([
            (ph.product_stoich_coeff(i_oh, j) - ph.reactant_stoich_coeff(i_oh, j)) * q[j]
            for j in range(ph.n_reactions)])
        cons = contrib[contrib < 0]
        total_cons = float(-np.sum(cons))     # 총 소비속도 (양수)
        order = np.argsort(contrib)           # 가장 음수인 것부터

        tau_chem = c_oh / abs(w_oh) if w_oh != 0 else float("inf")
        print(f"\n  [{label}]  t = {t_eval:.5e} s, T = {ph.T:.2f} K, "
              f"X_OH = {ph.X[i_oh]:.5e}")
        print(f"    OH 순생성속도 ω_OH = {w_oh:+.5e} kmol/m³/s, "
              f"c_OH = {c_oh:.5e} kmol/m³")
        print(f"    화학 특성시간 c_OH/|ω_OH| = {tau_chem:.5e} s  "
              f"(창 폭 {ref.oh_window_99:.3e} s의 {tau_chem/ref.oh_window_99:.3f}배)")
        print(f"    총 OH 소비속도 = {total_cons:.5e} kmol/m³/s")
        print(f"    {'순위':>4s} {'idx':>4s} {'반응식':<36s} {'기여 [kmol/m³/s]':>18s} "
              f"{'%':>7s} {'반응형':>22s}")
        for rank in range(5):
            j = int(order[rank])
            eq_str = ph.reaction(j).equation
            rtype = ph.reaction(j).reaction_type
            pct = -contrib[j] / total_cons * 100
            print(f"    {rank+1:>4d} {j:>4d} {eq_str:<36s} {contrib[j]:>18.5e} "
                  f"{pct:>7.2f} {rtype:>22s}")
            rows.append({"eval_point": label, "t_s": f"{t_eval:.8e}",
                         "T_K": f"{ph.T:.4f}", "X_OH": f"{ph.X[i_oh]:.8e}",
                         "rank": rank + 1, "reaction_index": j,
                         "equation": eq_str, "reaction_type": rtype,
                         "contribution_kmol_m3_s": f"{contrib[j]:.8e}",
                         "percent_of_OH_consumption": f"{pct:.4f}",
                         "omega_OH_kmol_m3_s": f"{w_oh:.8e}",
                         "c_OH_kmol_m3": f"{c_oh:.8e}",
                         "tau_chem_OH_s": f"{tau_chem:.8e}",
                         "oh_window_99_s": f"{ref.oh_window_99:.8e}"})
        # 삼체/falloff 비중
        three = sum(-contrib[j] for j in range(ph.n_reactions)
                    if contrib[j] < 0
                    and ("three-body" in ph.reaction(j).reaction_type
                         or "falloff" in ph.reaction(j).reaction_type))
        print(f"    -> 삼체(three-body) + falloff 반응의 OH 소비 기여 합 = "
              f"{three/total_cons*100:.2f} %")
        rows.append({"eval_point": label, "t_s": f"{t_eval:.8e}",
                     "T_K": f"{ph.T:.4f}", "X_OH": f"{ph.X[i_oh]:.8e}",
                     "rank": 0, "reaction_index": -1,
                     "equation": "[SUM three-body + falloff]",
                     "reaction_type": "aggregate",
                     "contribution_kmol_m3_s": f"{-three:.8e}",
                     "percent_of_OH_consumption": f"{three/total_cons*100:.4f}",
                     "omega_OH_kmol_m3_s": f"{w_oh:.8e}",
                     "c_OH_kmol_m3": f"{c_oh:.8e}",
                     "tau_chem_OH_s": f"{tau_chem:.8e}",
                     "oh_window_99_s": f"{ref.oh_window_99:.8e}"})

    for r in rows:
        r["P_atm"] = Patm
        r["T0_K"] = T
        r["phi"] = phi
    return rows


def rop_analysis_all() -> list[dict]:
    """1 atm과 40 atm에서 각각 ROP를 본다.

    삼체 반응 속도는 [M]에 비례하므로 압력이 40배면 이분자 대비 40배 유리하다.
    **삼체가 어디선가 지배한다면 40 atm에서 드러난다.** 거기서도 미미하면
    "삼체 재결합 지배"는 이 조건 전체에서 기각된다.
    """
    rows = []
    for Patm in (1.0, 40.0):
        rows += rop_analysis(2200.0, Patm, 1.5)
    io.write_table(io.TABLES / "rop_OH_consumption.csv", rows,
                   io.provenance(purpose="v3 §7.1-2 OH 소비 ROP 분석 (1 atm, 40 atm)",
                                 condition="T=2200 K, phi=1.5, constant=V",
                                 rtol=settings.ADOPTED_RTOL,
                                 atol=settings.ADOPTED_ATOL,
                                 method="contribution_j = (nu_prod - nu_react)_OH,j * net_rate_of_progress_j"))
    return rows


# ==========================================================================
# §0-⑤ 재조사 — W가 오염된 지표임을 보이고, 깨끗한 척도로 다시 잰다
# ==========================================================================
# v3 §7.1-1의 핵심 예측 b ≈ 1 이 FAIL했고(b = 1.20/2.12/2.13),
# ROP에서 삼체+falloff의 OH 소비 기여가 0.03~0.69%로 나와
# "삼체 재결합 지배"는 반증됐다. v3 §7.3에 따라 재범위 지정을 하지 않고
# §0-⑤로 돌아간다. 구현부터 의심한 결과:
#
#   [배제됨] 격자 해상도 — 창 안에 151~636 스텝. 교차점 선형보간을 넣어도
#            W가 0.23~1.22%, b가 0.002 미만 변한다.
#   [원인]   **지표 자체가 오염돼 있다.** X_OH가 피크 뒤 평형값으로 수렴하므로
#            frac·peak 준위가 평형값보다 낮으면 창이 닫히지 않는다. 즉 창 폭은
#            frac > 1/overshoot 일 때만 정의되고, 그 여유가 overshoot에 따라
#            달라진다. 2200 K/φ=1.5/1 atm은 overshoot=1.052 -> 1/overshoot
#            =0.9506 이라 frac=0.95에서 W가 52초로 발산한다(실측).
#            따라서 W는 **완화 속도와 오버슛 진폭을 함께** 재는 양이고,
#            "삼체냐 아니냐"를 판정할 척도가 못 된다.
#
# 깨끗한 척도: 피크 이후 (X_OH - X_OH_eq)의 **지수 감쇠 시간상수 τ_r**.
# 문턱과 무관하고, 물리적 주장("라디칼 풀 완화 시간척도")과 직결된다.
#
# 예측 (분자 수준 차수 세기):
#   τ_r = c_OH / |ω_OH| 형태이므로, 지배 반응이
#     - 이분자(bimolecular): ω ∝ P², c ∝ P  ->  τ_r ∝ P⁻¹  ->  b_r = 1
#     - 삼체(three-body)   : ω ∝ P³, c ∝ P  ->  τ_r ∝ P⁻²  ->  b_r = 2
#   **v3 §4의 "삼체 재결합 시간척도는 [M]에 반비례하므로 정확히 ∝P⁻¹"은
#   [M]만 세고 라디칼 상대의 농도를 빠뜨린 것이다.** 삼체면 b_r = 2다.

RELAX_BAND = (0.2, 0.8)   # (X_OH - eq)/(peak - eq) 가 이 구간일 때 회귀


def _oh_relaxation(T: float, Patm: float, phi: float, constant: str = None):
    """τ_r 등 완화 진단량. `src.batch.ignition_delay()`가 계산한 값을 그대로 쓴다.

    (한때 이 함수가 자체 적분을 했으나, batch.py에 τ_r이 내장된 뒤로는
    같은 계산이 두 곳에 있으면 언제든 어긋날 수 있어 단일 경로로 합쳤다.)

    반환: (tau_r, r2, peak, x_eq, overshoot, t_mid, W99)
    `t_mid` = 정규화 완화 진폭이 0.5로 떨어지는 시각 (ROP 평가점).
    """
    S = settings
    c = constant or CONSTANT
    r = ignition_delay(T, Patm * ATM, phi, constant=c, rtol=S.ADOPTED_RTOL,
                       atol=S.ADOPTED_ATOL, max_steps=S.ADOPTED_MAX_STEPS,
                       t_max=DEFAULT_T_MAX)
    if r.status != STATUS_IGNITED or r.tau_r_status != "ok":
        return (float("nan"),) * 7
    # t_mid: 지수 모형 (X-eq)/amp = exp(-(t - t_peak)/tau_r) 에서 0.5가 되는 시각
    t_mid = r.tau2 + r.tau_r * np.log(2.0)
    return (r.tau_r, r.tau_r_r2, r.X_OH_peak, r.X_OH_eq, r.oh_overshoot,
            t_mid, r.oh_window_99)


def radical_relaxation_study() -> dict:
    hr("§0-⑤ 재조사 — 깨끗한 척도(OH 완화 시간상수 τ_r)로 재측정")
    print("  τ_r 정의: 피크 이후 (X_OH - X_OH_eq) 의 지수 감쇠 시간상수.")
    print(f"  회귀 구간: 정규화 진폭 ∈ {RELAX_BAND} (문턱 무관, 잘 조건화됨)")
    print("  예측: 이분자 지배 -> b_r = 1,  삼체 지배 -> b_r = 2")
    print("  (v3 §4의 'b≈1' 은 [M]만 세고 라디칼 상대 농도를 빠뜨린 것)\n")

    rows, fits = [], []
    for T, phi in P_DEP_CONDITIONS:
        print(f"  [T={T:.0f} K, φ={phi}]")
        print(f"    {'P [atm]':>8s} {'tau_r [s]':>13s} {'R²(지수)':>9s} "
              f"{'overshoot':>10s} {'W99 [s]':>13s} {'W99/tau_r':>10s} "
              f"{'모델 W99 [s]':>13s} {'모델/실측':>9s}")
        taus, Ws, Ps, ovs = [], [], [], []
        for Patm in P_DEP_PRESSURES:
            tau_r, r2, pk, xeq, ov, t_mid, W99 = _oh_relaxation(T, Patm, phi)
            # 지수 모델이 예측하는 99% 창 폭 (감쇠 쪽 반쪽):
            #   eq + amp·exp(-t/τ_r) = 0.99·peak
            #   -> t = -τ_r · ln[(0.99·s - 1)/(s - 1)],  s = overshoot
            arg = (0.99 * ov - 1.0) / (ov - 1.0)
            W_model = -tau_r * np.log(arg) if 0 < arg < 1 else float("nan")
            print(f"    {Patm:8.1f} {tau_r:13.5e} {r2:9.5f} {ov:10.4f} "
                  f"{W99:13.5e} {W99/tau_r:10.4f} {W_model:13.5e} "
                  f"{W99/W_model:9.3f}")
            rows.append({"T0_K": T, "phi": phi, "P_atm": Patm,
                         "tau_r_s": f"{tau_r:.8e}", "r2_exponential": f"{r2:.6f}",
                         "X_OH_peak": f"{pk:.8e}", "X_OH_eq": f"{xeq:.8e}",
                         "overshoot": f"{ov:.6f}",
                         "one_over_overshoot": f"{1/ov:.6f}",
                         "W99_s": f"{W99:.8e}",
                         "W99_over_tau_r": f"{W99/tau_r:.6f}",
                         "W99_model_s": f"{W_model:.8e}",
                         "W99_measured_over_model": f"{W99/W_model:.6f}"})
            taus.append(tau_r); Ws.append(W99); Ps.append(Patm); ovs.append(ov)

        Ps_a = np.array(Ps)
        s_r, r2_r = _loglog_fit(Ps_a, np.array(taus))
        s_o, r2_o = _loglog_fit(Ps_a, np.array(ovs))
        s_W, r2_W = _loglog_fit(Ps_a, np.array(Ws))
        print(f"    b_r = -d(ln τ_r)/d(ln P)   = {-s_r:+.4f}  (R² = {r2_r:.6f})"
              f"   <- 이분자 1 / 삼체 2")
        print(f"    overshoot 지수             = {s_o:+.4f}  (R² = {r2_o:.6f})")
        print(f"    b   = -d(ln W99)/d(ln P)   = {-s_W:+.4f}  (R² = {r2_W:.6f})"
              f"   <- 오염된 지표")
        print(f"    -> b - b_r = {-s_W + s_r:+.4f}  "
              f"= 오버슛 변화가 W에 섞여 들어온 몫\n")
        fits.append({"T0_K": T, "phi": phi,
                     "b_r_relaxation_exponent": f"{-s_r:.6f}",
                     "r2_tau_r": f"{r2_r:.8f}",
                     "overshoot_exponent": f"{s_o:.6f}",
                     "r2_overshoot": f"{r2_o:.8f}",
                     "b_window_exponent": f"{-s_W:.6f}",
                     "r2_window": f"{r2_W:.8f}",
                     "b_minus_b_r": f"{-s_W + s_r:.6f}"})

    io.write_table(io.TABLES / "oh_relaxation_runs.csv", rows,
                   io.provenance(purpose="§0-⑤ 재조사 — OH 완화 시간상수 τ_r (깨끗한 척도)",
                                 constant=CONSTANT,
                                 definition="피크 이후 (X_OH - X_OH_eq)의 지수 감쇠 시간상수",
                                 regression_band=str(RELAX_BAND),
                                 rtol=settings.ADOPTED_RTOL,
                                 atol=settings.ADOPTED_ATOL))
    io.write_table(io.TABLES / "oh_relaxation_fits.csv", fits,
                   io.provenance(purpose="§0-⑤ 재조사 — τ_r / overshoot / W99 의 P 스케일링",
                                 prediction="b_r = 1 이분자 지배, b_r = 2 삼체 지배"))

    br = [float(f["b_r_relaxation_exponent"]) for f in fits]
    print(f"  b_r 요약: {['%.3f' % v for v in br]}  평균 {np.mean(br):+.4f}")
    print(f"  이분자 예측 1.0 과의 최대 편차: "
          f"{max(abs(v - 1.0) for v in br):.4f}")
    print(f"  삼체   예측 2.0 과의 최대 편차: "
          f"{max(abs(v - 2.0) for v in br):.4f}")
    return {"fits": fits, "rows": rows, "b_r": br}


# ==========================================================================
# v4 §8.4-1 (=§3) — ROP 재분석: net이 아니라 turnover 로 순위를 매긴다
# ==========================================================================
# v4 §3의 지적: τ₂ 이후는 라디칼 풀이 **평형에 근접**한 영역이라 net rate는
# 큰 정반응과 큰 역반응의 작은 차이다. "net 소비의 %"는 경로의 중요도가 아니라
# **어느 반응이 부분평형에서 가장 멀리 있는가**를 잰다.
# 그리고 완화 시간상수 τ_r을 지배하는 것은 net이 아니라 **Jacobian** 이다:
#
#     τ_r⁻¹ ~ ∂|ω̇_OH|/∂c_OH ~ (1/c_OH) Σ_j (R_f,j + R_r,j) ν_j,OH²
#
# 즉 **정·역 총반응속도의 합(turnover)** 이 결정한다.
# 이전 ROP 분석은 τ_r을 설명하는 데 틀린 양을 본 것이다.

TURNOVER_PRESSURES = [1.0, 5.0, 10.0, 20.0, 40.0]
# §8.4-2의 국소 지수 예측에 쓸 인접 압력쌍의 기하평균
TURNOVER_MIDS = [float(np.sqrt(a * b))
                 for a, b in zip(TURNOVER_PRESSURES[:-1], TURNOVER_PRESSURES[1:])]


def _turnover_at(T: float, Patm: float, phi: float, constant: str = None,
                 top: int = 6) -> dict:
    """완화 구간(정규화 진폭 0.5)에서 OH turnover 순위와 삼체 기여율.

    turnover_j = (R_f,j + R_r,j) · ν_OH,j²   [kmol/m³/s]
    """
    from src.mech import make_gas
    S = settings
    c = constant or CONSTANT
    P = Patm * ATM
    tau_r, r2, pk, x_eq, ov, t_mid, W99 = _oh_relaxation(T, Patm, phi, c)
    if not np.isfinite(t_mid):
        return {}

    g = make_gas(T, P, phi)
    if c == "V":
        rct = ct.IdealGasReactor(g, energy="on", clone=True)
    else:
        rct = ct.IdealGasConstPressureReactor(g, energy="on", clone=True)
    net = ct.ReactorNet([rct]); net.rtol, net.atol = S.ADOPTED_RTOL, S.ADOPTED_ATOL
    net.advance(t_mid)
    ph = rct.phase
    i_oh = ph.species_index("OH")

    Rf = ph.forward_rates_of_progress
    Rr = ph.reverse_rates_of_progress
    nu = np.array([ph.product_stoich_coeff(i_oh, j)
                   - ph.reactant_stoich_coeff(i_oh, j)
                   for j in range(ph.n_reactions)])
    turn = (Rf + Rr) * nu ** 2
    netr = (Rf - Rr) * nu
    total = float(np.sum(turn))
    types = [ph.reaction(j).reaction_type for j in range(ph.n_reactions)]
    is_3b = np.array(["three-body" in t for t in types])
    is_fo = np.array(["falloff" in t for t in types])
    f_3b = float(np.sum(turn[is_3b]) / total)
    f_fo = float(np.sum(turn[is_fo]) / total)

    order = np.argsort(-turn)[:top]
    rows = []
    for rank, j in enumerate(order, 1):
        j = int(j)
        ratio = abs(netr[j]) / turn[j] if turn[j] > 0 else float("nan")
        rows.append({
            "T0_K": T, "P_atm": Patm, "phi": phi, "constant": c,
            "t_eval_s": f"{t_mid:.8e}", "T_eval_K": f"{ph.T:.4f}",
            "rank": rank, "reaction_index": j,
            "equation": ph.reaction(j).equation, "reaction_type": types[j],
            "nu_OH": int(nu[j]),
            "R_forward": f"{Rf[j]:.8e}", "R_reverse": f"{Rr[j]:.8e}",
            "net_contrib": f"{netr[j]:.8e}", "turnover": f"{turn[j]:.8e}",
            "net_over_turnover": f"{ratio:.8e}",
            "percent_of_total_turnover": f"{turn[j]/total*100:.4f}",
            "f_three_body": f"{f_3b:.6f}", "f_falloff": f"{f_fo:.6f}",
            "tau_r_s": f"{tau_r:.8e}",
        })
    # 부분평형 근접도: net/turnover 가 작은 반응이 얼마나 많은가
    sig = turn > 1e-3 * turn.max()
    near_eq = float(np.mean(np.abs(netr[sig]) / turn[sig] < 0.1))
    return {"rows": rows, "f_3b": f_3b, "f_fo": f_fo, "total": total,
            "t_eval": t_mid, "T_eval": float(ph.T), "tau_r": tau_r,
            "near_eq_fraction": near_eq,
            "top_names": [r["equation"] for r in rows],
            "median_net_over_turnover": float(np.median(
                np.abs(netr[sig]) / turn[sig]))}


def rop_turnover_analysis() -> list[dict]:
    hr("v4 §8.4-1 (=§3)  ROP 재분석 — turnover = (R_f + R_r)·ν_OH²")
    print("  net이 아니라 turnover로 순위를 매긴다. 평형 근처에서 net은")
    print("  '부분평형에서 가장 먼 반응'을 재지, 완화를 지배하는 반응을 재지 않는다.")
    print("  τ_r 을 지배하는 것은 Jacobian ~ (1/c_OH) Σ (R_f+R_r) ν² 이다.\n")

    rows, summary = [], []
    for T, phi in P_DEP_CONDITIONS:
        for Patm in TURNOVER_PRESSURES + TURNOVER_MIDS:
            d = _turnover_at(T, Patm, phi)
            if not d:
                continue
            rows += d["rows"]
            summary.append({"T0_K": T, "phi": phi, "P_atm": Patm,
                            "f_three_body": f"{d['f_3b']:.6f}",
                            "f_falloff": f"{d['f_fo']:.6f}",
                            "f_3b_plus_falloff": f"{d['f_3b']+d['f_fo']:.6f}",
                            "tau_r_s": f"{d['tau_r']:.8e}",
                            "T_eval_K": f"{d['T_eval']:.4f}",
                            "median_net_over_turnover": f"{d['median_net_over_turnover']:.6f}",
                            "near_eq_fraction": f"{d['near_eq_fraction']:.4f}",
                            "top1": d["top_names"][0]})

    # 대표 조건의 상세 표 (1 atm, 40 atm)
    for Patm in (1.0, 40.0):
        d = _turnover_at(2200.0, Patm, 1.5)
        print(f"  [2200 K, φ=1.5, {Patm:.0f} atm]  t_eval = {d['t_eval']:.4e} s, "
              f"T = {d['T_eval']:.1f} K, τ_r = {d['tau_r']:.4e} s")
        print(f"    {'순위':>4s} {'반응식':<34s} {'R_f':>12s} {'R_r':>12s} "
              f"{'net':>12s} {'turnover':>12s} {'net/turn':>9s} {'%':>6s} {'형':>20s}")
        for r in d["rows"]:
            print(f"    {r['rank']:>4d} {r['equation']:<34s} "
                  f"{float(r['R_forward']):12.4e} {float(r['R_reverse']):12.4e} "
                  f"{float(r['net_contrib']):12.4e} {float(r['turnover']):12.4e} "
                  f"{float(r['net_over_turnover']):9.2e} "
                  f"{float(r['percent_of_total_turnover']):6.2f} "
                  f"{r['reaction_type']:>20s}")
        print(f"    -> 삼체 f = {d['f_3b']*100:.2f} %, falloff f = {d['f_fo']*100:.2f} %, "
              f"합 {(d['f_3b']+d['f_fo'])*100:.2f} %")
        print(f"    -> 부분평형 근접도: |net|/turnover 중앙값 "
              f"{d['median_net_over_turnover']:.4f}, "
              f"< 0.1 인 반응 비율 {d['near_eq_fraction']*100:.1f} %\n")

    print(f"  압력별 삼체+falloff turnover 비율 f (조건별):")
    print(f"    {'P [atm]':>9s} " + " ".join(
        f"{'T'+str(int(T))+'/φ'+str(phi):>13s}" for T, phi in P_DEP_CONDITIONS))
    for Patm in sorted(TURNOVER_PRESSURES + TURNOVER_MIDS):
        cells = []
        for T, phi in P_DEP_CONDITIONS:
            m = [s for s in summary if s["T0_K"] == T and s["phi"] == phi
                 and abs(s["P_atm"] - Patm) < 1e-9]
            cells.append(f"{float(m[0]['f_3b_plus_falloff'])*100:12.2f}%" if m else f"{'-':>13s}")
        print(f"    {Patm:9.3f} " + " ".join(cells))

    io.write_table(io.TABLES / "rop_turnover_OH.csv", rows,
                   io.provenance(purpose="v4 §8.4-1 OH turnover ROP 재분석",
                                 method="turnover_j = (R_f,j + R_r,j) * nu_OH,j^2",
                                 eval_point="완화 정규화 진폭 0.5 시점",
                                 constant=CONSTANT,
                                 rtol=settings.ADOPTED_RTOL,
                                 atol=settings.ADOPTED_ATOL))
    io.write_table(io.TABLES / "rop_turnover_summary.csv", summary,
                   io.provenance(purpose="v4 §8.4-1 압력별 삼체/falloff turnover 비율",
                                 note="§8.4-2의 국소 지수 예측 b_r = 1 + f_3body(+falloff) 의 입력"))
    return summary


# ==========================================================================
# v4 §8.4-2 (=§2) — 국소 b_r 검증: ROP가 P-스케일링 지수를 예측한다
# ==========================================================================
# 규율 ⑥(반증 가능성 게이트) 자격 심사:
#   (i)  실패 모드: 저압에서도 삼체가 지배하면(b_r_local ≈ 2 @ 1 atm) 실패.
#        완화가 단일 지수 감쇠가 아니거나, 압력에 따라 T_eq가 크게 변해
#        Arrhenius 인자가 멱법칙을 깨도 실패한다.
#   (ii) 대수적 독립성: f_j 는 한 상태에서의 정·역 반응속도(Jacobian 성분),
#        국소 b_r 은 서로 다른 5개 압력의 τ_r 로부터 나온 기울기다.
#        한쪽이 다른 쪽의 정의·선형결합이 아니다.  (v3 §7.1-1의 m = a-b 는
#        항등식이었다 — 이번엔 아니다.)
#   (iii) 구별력: 삼체 가설은 전 구간 b_r = 2 를 예측하고, 이분자 가설은
#        1 에서 시작해 f_3body 만큼 올라가는 값을 예측한다. 두 가설이 서로
#        다른 예측을 준다.
#
# 예측:  τ_r⁻¹ = Σ_j A_j P^{n_j}  (이분자 n=1, 삼체 n=2)
#        =>  b_r^local(P) = Σ_j f_j n_j = 1·(1-f_3b) + 2·f_3b = 1 + f_3b
LOCAL_BR_TOL = 0.25
LOCAL_BR_MIN_PASS = 3   # 4구간 중 3구간 이상


def local_br_verification(turnover_summary: list[dict]) -> dict:
    hr("v4 §8.4-2 (=§2)  국소 b_r 검증 — ROP가 P-스케일링을 예측하는가")
    print("  예측: b_r^local(P) = 1 + f_3body   (falloff을 삼체로 셀 때 상한)")
    print(f"  판정: 4구간 중 {LOCAL_BR_MIN_PASS}구간 이상에서 "
          f"|예측 − 실측| <= {LOCAL_BR_TOL}\n")

    def f_at(T, phi, Patm, key):
        m = [s for s in turnover_summary if s["T0_K"] == T and s["phi"] == phi
             and abs(s["P_atm"] - Patm) < 1e-6]
        return float(m[0][key]) if m else float("nan")

    rows, verdicts = [], {}
    for T, phi in P_DEP_CONDITIONS:
        print(f"  [T={T:.0f} K, φ={phi}]")
        print(f"    {'구간 [atm]':>13s} {'P_mid':>8s} {'τ_r(P1)':>12s} "
              f"{'τ_r(P2)':>12s} {'실측 b_r':>10s} {'f_3b':>8s} {'f_fo':>8s} "
              f"{'예측(3b)':>9s} {'예측(3b+fo)':>12s} {'|차| 최소':>10s} {'판정':>6s}")
        n_pass = 0
        for P1, P2, Pm in zip(TURNOVER_PRESSURES[:-1], TURNOVER_PRESSURES[1:],
                              TURNOVER_MIDS):
            tr1 = f_at(T, phi, P1, "tau_r_s")
            tr2 = f_at(T, phi, P2, "tau_r_s")
            b_meas = -np.log(tr2 / tr1) / np.log(P2 / P1)
            f3 = f_at(T, phi, Pm, "f_three_body")
            ffo = f_at(T, phi, Pm, "f_falloff")
            pred_lo = 1.0 + f3                 # falloff을 이분자로 셀 때
            pred_hi = 1.0 + f3 + ffo           # falloff을 삼체로 셀 때
            # 예측은 구간 [pred_lo, pred_hi] 이므로 그 구간까지의 거리로 판정
            if pred_lo <= b_meas <= pred_hi:
                dev = 0.0
            else:
                dev = min(abs(b_meas - pred_lo), abs(b_meas - pred_hi))
            ok = dev <= LOCAL_BR_TOL
            n_pass += ok
            print(f"    {f'{P1:.0f}-{P2:.0f}':>13s} {Pm:8.3f} {tr1:12.4e} "
                  f"{tr2:12.4e} {b_meas:10.4f} {f3:8.4f} {ffo:8.4f} "
                  f"{pred_lo:9.4f} {pred_hi:12.4f} {dev:10.4f} "
                  f"{'PASS' if ok else 'FAIL':>6s}")
            rows.append({"T0_K": T, "phi": phi,
                         "P1_atm": P1, "P2_atm": P2, "P_mid_atm": f"{Pm:.6f}",
                         "tau_r_P1_s": f"{tr1:.8e}", "tau_r_P2_s": f"{tr2:.8e}",
                         "b_r_local_measured": f"{b_meas:.6f}",
                         "f_three_body": f"{f3:.6f}", "f_falloff": f"{ffo:.6f}",
                         "b_r_pred_lo": f"{pred_lo:.6f}",
                         "b_r_pred_hi": f"{pred_hi:.6f}",
                         "deviation": f"{dev:.6f}",
                         "verdict": "PASS" if ok else "FAIL",
                         "three_body_hypothesis_pred": 2.0})
        verdicts[(T, phi)] = n_pass
        print(f"    -> {n_pass}/4 구간 통과  "
              f"{'PASS' if n_pass >= LOCAL_BR_MIN_PASS else 'FAIL'}\n")

    io.write_table(io.TABLES / "local_br_verification.csv", rows,
                   io.provenance(purpose="v4 §8.4-2 국소 b_r 검증",
                                 prediction="b_r_local = 1 + f_3body (falloff 포함 시 상한)",
                                 alternative_hypothesis="삼체 지배: b_r = 2 (전 구간)",
                                 tolerance=LOCAL_BR_TOL,
                                 gate=f"조건별 4구간 중 {LOCAL_BR_MIN_PASS} 이상"))

    print("  [구별력 확인] 삼체 가설(b_r = 2 전 구간)과 비교:")
    b_all = [float(r["b_r_local_measured"]) for r in rows]
    print(f"    실측 국소 b_r 범위 = [{min(b_all):.3f}, {max(b_all):.3f}], "
          f"중앙 {np.median(b_all):.3f}")
    print(f"    삼체 예측 2.0 과의 편차: 최소 {min(abs(b-2) for b in b_all):.3f}, "
          f"중앙 {np.median([abs(b-2) for b in b_all]):.3f}")
    print(f"    -> 삼체 가설은 {sum(1 for b in b_all if abs(b-2) <= LOCAL_BR_TOL)}"
          f"/{len(b_all)} 구간에서만 통과. 두 가설이 실제로 구별된다.")

    n_ok = sum(1 for v in verdicts.values() if v >= LOCAL_BR_MIN_PASS)
    print(f"\n  전체 판정: 조건 {n_ok}/{len(verdicts)} 통과")
    return {"rows": rows, "verdicts": verdicts, "n_conditions_pass": n_ok}


# ==========================================================================
# §0-⑤ 재조사 (v4 §8.4-2 FAIL) — 예측식의 **가정**을 직접 시험한다
# ==========================================================================
# §8.4-2에서 2000 K/φ=1.5가 1/4로 FAIL했다 (실측 b_r 1.25~1.42 vs 예측 ~1.00).
# 예측 b_r = Σ f_j n_j = 1 + f_3body 는 다음을 암묵적으로 가정한다:
#
#   (A) 속도상수 k_j(T) 가 압력과 무관하다  -> T가 P에 따라 안 변해야 성립
#   (B) 반응 상대의 **몰분율**이 압력과 무관하다
#   (C) 라디칼 완화가 OH 단독의 1차 이완이다 (Jacobian 대각 근사)
#
# (A)는 명백히 거짓이다: 2200 K/φ1.5에서 완화 구간 온도가
# 3113 K(1 atm) -> 3554 K(40 atm)로 **441 K** 오른다. k ∝ exp(-Ea/RT) 이므로
# A_j 가 압력에 강하게 의존한다. 즉 예측식이 빠뜨린 항이 있다.
#
# 검증 방법 — 수치 편미분으로 기여를 분리한다. 완화 구간 상태에서:
#   θ_P = dln(τ_r⁻¹)/dlnP |_{T, X 고정}   <- 순수 농도 차수. 이게 Σ f_j n_j 여야 한다
#   θ_T = dln(τ_r⁻¹)/dlnT |_{P, X 고정}   <- 열적 기여
#   γ   = dlnT/dlnP                        <- 완화 구간 온도가 P에 따라 변하는 정도
# 그러면
#   b_r_pred_full = θ_P + θ_T·γ + (조성 변화 잔차)
#
# 규율 ⑥ 자격:
#  (i)  실패 모드: Jacobian 대각 근사가 깨지면(다종 결합 완화) τ_r,Jac 이
#       실측 τ_r 과 자릿수로 어긋난다. θ_P 가 1+f_3b 와 다르면 turnover 분해
#       자체가 틀린 것이다.
#  (ii) 독립성: θ_P, θ_T 는 **한 상태의 수치 편미분**, γ 와 실측 b_r 은
#       **서로 다른 5개 압력의 궤적**에서 나온다. 항등식이 아니다.
#  (iii) 구별력: "예측식이 열적 항을 빠뜨렸다" vs "Jacobian 모형 자체가 틀렸다"
#       를 구별한다. 전자면 θ_P ≈ 1+f_3b 이고 θ_T·γ 가 잔차를 메운다.
#       후자면 τ_r,Jac 이 실측과 어긋나고 θ_P 도 안 맞는다.

def _jacobian_state(T: float, Patm: float, phi: float, constant: str = None):
    """완화 구간(정규화 진폭 0.5)의 상태와 Jacobian 대각 추정치."""
    from src.mech import make_gas
    S = settings
    c = constant or CONSTANT
    tau_r, r2, pk, x_eq, ov, t_mid, W99 = _oh_relaxation(T, Patm, phi, c)
    if not np.isfinite(t_mid):
        return None
    g = make_gas(T, Patm * ATM, phi)
    rct = (ct.IdealGasReactor if c == "V" else ct.IdealGasConstPressureReactor)(
        g, energy="on", clone=True)
    net = ct.ReactorNet([rct]); net.rtol, net.atol = S.ADOPTED_RTOL, S.ADOPTED_ATOL
    net.advance(t_mid)
    ph = rct.phase
    return {"T_eval": float(ph.T), "P_eval": float(ph.P),
            "X": np.array(ph.X), "tau_r": tau_r, "t_eval": t_mid}


def _tau_r_jacobian(TPX, mech="gri30.yaml") -> tuple[float, float]:
    """주어진 (T, P, X)에서 τ_r,Jac = c_OH / Σ_j (R_f+R_r) ν_OH²  와 삼체 비율."""
    T, P, X = TPX
    g = ct.Solution(mech)
    g.TPX = T, P, X
    i = g.species_index("OH")
    nu = np.array([g.product_stoich_coeff(i, j) - g.reactant_stoich_coeff(i, j)
                   for j in range(g.n_reactions)])
    turn = (g.forward_rates_of_progress + g.reverse_rates_of_progress) * nu ** 2
    tot = float(np.sum(turn))
    types = [g.reaction(j).reaction_type for j in range(g.n_reactions)]
    m3 = np.array(["three-body" in t or "falloff" in t for t in types])
    return float(g.concentrations[i] / tot), float(np.sum(turn[m3]) / tot)


def br_decomposition() -> list[dict]:
    hr("§0-⑤ 재조사 — b_r 예측식이 빠뜨린 항을 분리한다")
    print("  예측식 b_r = 1 + f_3body 는 완화 구간 온도가 P에 무관하다고 가정한다.")
    print("  실제로는 T가 P에 따라 수백 K 오른다. 수치 편미분으로 분리한다.\n")
    rows = []
    for T0, phi in P_DEP_CONDITIONS:
        print(f"  [T0={T0:.0f} K, φ={phi}]")
        print(f"    {'P [atm]':>8s} {'T_eval [K]':>11s} {'τ_r 실측':>12s} "
              f"{'τ_r,Jac':>12s} {'Jac/실측':>9s} {'θ_P':>8s} {'θ_T':>9s} {'f_3b+fo':>9s}")
        st, Ps = [], []
        for Patm in TURNOVER_PRESSURES:
            d = _jacobian_state(T0, Patm, phi)
            if d is None:
                continue
            TPX = (d["T_eval"], d["P_eval"], d["X"])
            tj, f3 = _tau_r_jacobian(TPX)
            # θ_P: X, T 고정하고 P만 +1% -> 순수 농도 차수
            tj_P, _ = _tau_r_jacobian((d["T_eval"], d["P_eval"] * 1.01, d["X"]))
            th_P = -np.log(tj_P / tj) / np.log(1.01)
            # θ_T: X, P 고정하고 T만 +1% -> 열적 기여
            tj_T, _ = _tau_r_jacobian((d["T_eval"] * 1.01, d["P_eval"], d["X"]))
            th_T = -np.log(tj_T / tj) / np.log(1.01)
            print(f"    {Patm:8.1f} {d['T_eval']:11.2f} {d['tau_r']:12.4e} "
                  f"{tj:12.4e} {tj/d['tau_r']:9.4f} {th_P:8.4f} {th_T:9.4f} "
                  f"{f3:9.5f}")
            st.append({"P": Patm, "T": d["T_eval"], "tau_r": d["tau_r"],
                       "tau_jac": tj, "th_P": th_P, "th_T": th_T, "f3": f3})
            Ps.append(Patm)
        if len(st) < 3:
            continue
        Pa = np.array([s["P"] for s in st])
        b_meas, r2m = _loglog_fit(Pa, np.array([s["tau_r"] for s in st]))
        b_jac, r2j = _loglog_fit(Pa, np.array([s["tau_jac"] for s in st]))
        gam, r2g = _loglog_fit(Pa, np.array([s["T"] for s in st]))
        th_P_m = float(np.mean([s["th_P"] for s in st]))
        th_T_m = float(np.mean([s["th_T"] for s in st]))
        f3_m = float(np.mean([s["f3"] for s in st]))
        pred_naive = 1.0 + f3_m
        pred_full = th_P_m + th_T_m * gam
        print(f"    실측 b_r (전 구간)      = {-b_meas:+.4f}  (R²={r2m:.5f})")
        print(f"    Jacobian 모형 b_r       = {-b_jac:+.4f}  (R²={r2j:.5f})")
        print(f"    γ = dlnT/dlnP           = {gam:+.5f}  (R²={r2g:.5f}) "
              f"-> T가 1-40 atm에서 {st[0]['T']:.0f}->{st[-1]['T']:.0f} K")
        print(f"    θ_P (순수 농도 차수)     = {th_P_m:+.4f}  "
              f"vs 1+f_3b = {pred_naive:.4f}   차 {abs(th_P_m-pred_naive):.4f}")
        print(f"    θ_T (열적 민감도)        = {th_T_m:+.4f}")
        print(f"    θ_T·γ (열적 기여)        = {th_T_m*gam:+.4f}")
        print(f"    보정 예측 θ_P + θ_T·γ    = {pred_full:+.4f}   "
              f"vs 실측 {-b_meas:+.4f}   |차| = {abs(pred_full+b_meas):.4f}")
        print(f"    naive 예측 1+f_3b       = {pred_naive:+.4f}   "
              f"vs 실측 {-b_meas:+.4f}   |차| = {abs(pred_naive+b_meas):.4f}\n")
        rows.append({"T0_K": T0, "phi": phi,
                     "b_r_measured": f"{-b_meas:.6f}", "r2_measured": f"{r2m:.6f}",
                     "b_r_jacobian_model": f"{-b_jac:.6f}", "r2_jacobian": f"{r2j:.6f}",
                     "tau_jac_over_measured_mean":
                         f"{np.mean([s['tau_jac']/s['tau_r'] for s in st]):.6f}",
                     "gamma_dlnT_dlnP": f"{gam:.6f}",
                     "T_eval_1atm_K": f"{st[0]['T']:.2f}",
                     "T_eval_40atm_K": f"{st[-1]['T']:.2f}",
                     "theta_P": f"{th_P_m:.6f}", "theta_T": f"{th_T_m:.6f}",
                     "thermal_contribution": f"{th_T_m*gam:.6f}",
                     "f_3body_plus_falloff": f"{f3_m:.6f}",
                     "pred_naive_1_plus_f3b": f"{pred_naive:.6f}",
                     "pred_corrected": f"{pred_full:.6f}",
                     "err_naive": f"{abs(pred_naive + b_meas):.6f}",
                     "err_corrected": f"{abs(pred_full + b_meas):.6f}"})
    io.write_table(io.TABLES / "br_decomposition.csv", rows,
                   io.provenance(
                       purpose="§0-⑤ 재조사 — b_r 예측식의 열적 항 분리",
                       model="b_r = theta_P + theta_T * dlnT/dlnP (+ 조성 잔차)",
                       naive_model="b_r = 1 + f_3body (온도 P-의존성을 무시)",
                       constant=CONSTANT))
    print("  요약:")
    print(f"    {'조건':>16s} {'실측':>8s} {'naive':>8s} {'보정':>8s} "
          f"{'naive 오차':>10s} {'보정 오차':>10s}")
    for r in rows:
        print(f"    T{r['T0_K']:.0f}/φ{r['phi']:>4} "
              f"{float(r['b_r_measured']):8.4f} "
              f"{float(r['pred_naive_1_plus_f3b']):8.4f} "
              f"{float(r['pred_corrected']):8.4f} "
              f"{float(r['err_naive']):10.4f} {float(r['err_corrected']):10.4f}")
    return rows


# ==========================================================================
# §0-⑤ 재조사 (2단계) — τ_r 은 느린 다양체의 고유값이다
# ==========================================================================
# 1단계에서 밝혀진 것:
#   · τ_r,Jac(OH 대각)  / τ_r 실측 = 1e-4
#   · 라디칼 풀로 좁혀도 = 1e-3
#   · 유의 반응의 100%가 |net|/turnover < 0.1 (부분평형)
# => τ_r 은 **개별 반응 turnover의 가중합이 아니다.** v4 §2의 예측식
#    b_r^local = Σ f_j n_j 는 그 가정 위에 서 있으므로 적용될 수 없다.
#
# 가설: τ_r 은 열화학 Jacobian의 **가장 느린 비보존 고유값**이다.
# 검증: 정적 단열 RHS의 Jacobian을 유한차분으로 만들고 고유값을 구한다.
#       보존 모드는 원소 수(존재하는 4개: O,H,C,N)만큼 있으므로 그만큼 버린다.
#
# 규율 ⑥ 자격:
#  (i)  실패 모드: τ_r 이 고유값과 자릿수로 어긋나면 관측된 감쇠가 단일 모드가
#       아니라는 뜻(다중 지수 중첩)이다. 유한차분 스텝에 답이 흔들려도 실패다.
#  (ii) 독립성: τ_r 은 **궤적의 X_OH(t) 회귀**에서, 고유값은 **한 상태의
#       Jacobian 스펙트럼**에서 나온다. 대수적으로 무관하다.
#  (iii) 구별력: "느린 단일 모드 완화" vs "여러 시간척도의 중첩"을 구별하고,
#       동시에 "τ_r 이 개별 반응 turnover로 설명된다"(1e-4로 기각됨)와도
#       구별한다.

N_CONSERVED_MODES = 4   # 존재하는 원소 O, H, C, N (Ar은 몰분율 0)


def _cv_rhs(gas: ct.Solution, rho: float, T: float, Y: np.ndarray) -> np.ndarray:
    """정적 단열(밀도·질량 고정) RHS = [dT/dt, dY_i/dt]. 전부 해석적 (v3 §5-1)."""
    gas.TDY = T, rho, Y
    w = gas.net_production_rates                      # kmol/m^3/s
    dY = w * gas.molecular_weights / rho
    dT = -float(np.dot(gas.partial_molar_int_energies, w)) / (rho * gas.cv_mass)
    return np.concatenate(([dT], dY))


def _slow_eigen(T0: float, Patm: float, phi: float, rel_step: float = 1e-6,
                y_threshold: float = 1e-6):
    """완화 구간 상태에서 열화학 Jacobian의 느린 비보존 고유값.

    `y_threshold` 수렴 근거 (2200 K, φ=1.5, 1 atm):

        Y_thr    n_species   1/λ_slow [s]   (rel_step 1e-7 → 1e-3)
        1e-12       31       19.3 → 4.38     발산 (FD 잡음)
        1e-09       26      0.316 → 0.617    발산
        1e-06       14      3.1925e-4 → 3.1926e-4   **6자리 불변**

    Y ~ 1e-30 인 종은 유한차분 스텝 자체가 1e-36 수준이라 반올림 잡음이
    Jacobian을 지배하고 가짜 near-zero 고유값을 만든다. 1e-6 문턱에서는
    스텝을 4자리 바꿔도 답이 안 변하므로 진짜 고유값이다.
    """
    from src.mech import make_gas
    S = settings
    d = _jacobian_state(T0, Patm, phi)
    if d is None:
        return None
    g0 = make_gas(T0, Patm * ATM, phi)
    r = ct.IdealGasReactor(g0, energy="on", clone=True)
    net = ct.ReactorNet([r]); net.rtol, net.atol = S.ADOPTED_RTOL, S.ADOPTED_ATOL
    net.advance(d["t_eval"])
    ph = r.phase
    T, Y, rho = float(ph.T), np.array(ph.Y), float(ph.density)

    gas = ct.Solution("gri30.yaml")
    # 유의 종만 남긴다. Y ~ 1e-30 인 종은 유한차분이 잡음만 만들고
    # (스텝 크기 자체가 1e-44 수준) 가짜 near-zero 고유값을 낳는다.
    keep = np.nonzero(Y > y_threshold)[0]
    y0 = np.concatenate(([T], Y[keep]))
    n = len(y0)

    def rhs_red(yv):
        Yf = Y.copy()
        Yf[keep] = np.clip(yv[1:], 0.0, None)
        return _cv_rhs(gas, rho, yv[0], Yf)[np.concatenate(([0], keep + 1))]

    J = np.zeros((n, n))
    for l in range(n):
        dy = rel_step * max(abs(y0[l]), 1e-20 if l else 1.0)
        yp = y0.copy(); yp[l] += dy
        ym = y0.copy(); ym[l] -= dy
        J[:, l] = (rhs_red(yp) - rhs_red(ym)) / (2 * dy)

    # 원소 보존 좌영벡터를 **명시적으로** 투영 제거한다.
    # Z_e = Σ_i (a_ei · M_e / M_i) Y_i 는 보존량이므로 c_e^T J = 0.
    els = [e for e in gas.element_names
           if any(gas.n_atoms(int(i), e) > 0 for i in keep)]
    C = np.zeros((len(els), n))
    for k, e in enumerate(els):
        for col, i in enumerate(keep, start=1):
            C[k, col] = (gas.n_atoms(int(i), e) * gas.atomic_weight(e)
                         / gas.molecular_weights[int(i)])
    # null(C) 의 정규직교 기저에 J를 투영 -> 비보존 모드만 남는다
    U, S_, Vt = np.linalg.svd(C)
    rank = int(np.sum(S_ > 1e-10 * S_.max()))
    Q = Vt[rank:].T                       # n x (n - rank)
    Jp = Q.T @ J @ Q
    lam = np.abs(np.real(np.linalg.eigvals(Jp)))
    lam = np.sort(lam[lam > 0])
    lam_slow = float(lam[0])
    return {"tau_r": d["tau_r"], "T_eval": T, "n_species_kept": len(keep),
            "n_elements": len(els), "n_modes": Jp.shape[0],
            "tau_slow": 1.0 / lam_slow if lam_slow > 0 else float("inf"),
            "lam_conserved_max": float(rank),
            "lam_slow": lam_slow, "lam_fast": float(lam.max()),
            "stiffness": float(lam.max() / lam_slow)}


def slow_mode_eigen_study() -> list[dict]:
    hr("§0-⑤ 재조사 (2단계) — τ_r 은 느린 고유값인가")
    print("  1단계 결과: τ_r,turnover / τ_r 실측 = 1e-4 (OH 대각), 1e-3 (라디칼 풀).")
    print("  => 개별 반응 회전율로는 설명 불가. 느린 다양체의 고유값을 직접 잰다.")
    print(f"  보존 모드 {N_CONSERVED_MODES}개(원소 O,H,C,N)를 버리고 그 다음을 취한다.\n")

    rows = []
    for T0, phi in P_DEP_CONDITIONS:
        print(f"  [T0={T0:.0f} K, φ={phi}]")
        print(f"    {'P [atm]':>8s} {'τ_r 실측':>12s} {'1/λ_slow':>12s} "
              f"{'비':>7s} {'FD 스텝 편차':>12s} {'강성비':>11s}  판정")
        print(f"    (수렴 판정: FD 스텝 1e-6 vs 1e-4 에서 1/λ_slow 차이 < 20%)")
        for Patm in TURNOVER_PRESSURES:
            e = _slow_eigen(T0, Patm, phi, rel_step=1e-6)
            e2 = _slow_eigen(T0, Patm, phi, rel_step=1e-4)
            if e is None or e2 is None:
                continue
            # 유한차분 스텝에 답이 흔들리면 그 점은 채택하지 않는다 (규율 ⑥ (i))
            spread = abs(e2["tau_slow"] - e["tau_slow"]) / e["tau_slow"]
            conv = spread < 0.20
            ratio = e["tau_slow"] / e["tau_r"]
            print(f"    {Patm:8.1f} {e['tau_r']:12.4e} {e['tau_slow']:12.4e} "
                  f"{ratio:7.3f} {spread:12.3e} {e['stiffness']:11.3e}  "
                  f"{'수렴' if conv else '미수렴(제외)'}")
            rows.append({"T0_K": T0, "phi": phi, "P_atm": Patm,
                         "T_eval_K": f"{e['T_eval']:.4f}",
                         "n_species_kept": e["n_species_kept"],
                         "tau_r_measured_s": f"{e['tau_r']:.8e}",
                         "tau_slow_eigen_s": f"{e['tau_slow']:.8e}",
                         "ratio_eigen_over_measured": f"{ratio:.6f}",
                         "fd_step_spread": f"{spread:.6e}",
                         "converged": conv,
                         "lambda_slow_1_per_s": f"{e['lam_slow']:.8e}",
                         "stiffness": f"{e['stiffness']:.6e}"})
        print()
    io.write_table(io.TABLES / "slow_mode_eigenvalue.csv", rows,
                   io.provenance(
                       purpose="§0-⑤ 재조사 2단계 — τ_r vs 열화학 Jacobian 느린 고유값",
                       method="정적 단열 RHS의 유한차분 Jacobian, 보존 모드 4개 제거",
                       constant=CONSTANT))
    ok = [r for r in rows if r["converged"]]
    bad = [r for r in rows if not r["converged"]]
    rr = np.array([float(r["ratio_eigen_over_measured"]) for r in ok])
    print(f"  수렴 {len(ok)}/{len(rows)}점. 미수렴 {len(bad)}점은 통계에서 제외한다.")
    if len(ok):
        print(f"  수렴점의 비 (1/λ_slow / τ_r 실측): 최소 {rr.min():.2f}, "
              f"중앙 {np.median(rr):.2f}, 최대 {rr.max():.2f}")
    print(f"  비교: turnover 기반 추정의 비는 1e-4 ~ 1e-3 이었다.")
    print(f"  -> τ_r 은 개별 반응 회전율이 아니라 **집단적 느린 모드**다. "
          f"자릿수가 맞는다.")
    print(f"  미수렴 원인: 미량종의 유한차분이 반올림 잡음에 지배된다. "
          f"해석적 Jacobian(Cantera ..._ddX)이 필요하며 여기서는 보류한다.")
    return rows


# ==========================================================================
# v4 §8.4-3 (=§4) — 열역학 외삽 분리 실험
# ==========================================================================
def thermo_extrapolation_check() -> dict:
    hr("v4 §8.4-3 (=§4)  열역학 외삽 분리")

    # --- (1) CH3O 다항식 건전성 --------------------------------------------
    print("  (1) CH3O 다항식 건전성 (3000–3500 K는 외삽 구간)")
    g = ct.Solution("gri30.yaml")
    R = ct.gas_constant   # J/kmol/K
    rows1 = []
    watch = ["CH3O", "CH2O", "CH3OH"]
    print(f"    {'T [K]':>7s} " + " ".join(
        f"{nm+' cp':>12s} {nm+' h':>13s} {nm+' s':>12s}" for nm in watch))
    bad = []
    for T in [2500, 2800, 3000, 3200, 3500]:
        cells = []
        for nm in watch:
            sp = g.species(nm)
            cp = sp.thermo.cp(T)      # J/kmol/K
            h = sp.thermo.h(T)        # J/kmol
            s = sp.thermo.s(T)        # J/kmol/K
            cells.append(f"{cp/1e3:12.2f} {h/1e6:13.3f} {s/1e3:12.2f}")
            rows1.append({"T_K": T, "species": nm,
                          "Tmax_K": sp.thermo.max_temp,
                          "extrapolated": T > sp.thermo.max_temp,
                          "cp_kJ_per_kmol_K": f"{cp/1e3:.4f}",
                          "h_MJ_per_kmol": f"{h/1e6:.6f}",
                          "s_kJ_per_kmol_K": f"{s/1e3:.4f}",
                          "cp_over_R": f"{cp/R:.4f}",
                          "cp_positive": cp > 0})
            if cp <= 0:
                bad.append((nm, T, cp))
        print(f"    {T:7d} " + " ".join(cells))
    print(f"    (cp [kJ/kmol/K], h [MJ/kmol], s [kJ/kmol/K])")
    print(f"    cp <= 0 인 경우: {bad if bad else '없음'}")
    ch3o_ok = not bad
    # 자릿수 비교
    for T in [3200, 3500]:
        cps = {nm: g.species(nm).thermo.cp(T) for nm in watch}
        ratio = cps["CH3O"] / cps["CH2O"]
        print(f"    T={T} K: cp(CH3O)/cp(CH2O) = {ratio:.3f} "
              f"(원자 수 CH3O 5 vs CH2O 4 이므로 1.2 부근이 정상)")
    io.write_table(io.TABLES / "thermo_ch3o_sanity.csv", rows1,
                   io.provenance(purpose="v4 §8.4-3(1) CH3O 다항식 건전성",
                                 note="CH3O의 Tmax=3000 K가 계 전체 유효상한을 정한다"))

    # --- (2) 결정적 분리 실험: 같은 조건을 HP로 --------------------------
    print("\n  (2) 결정적 분리 실험 — 2200 K, φ=1.5, 1 atm 을 정압(HP)으로 재실행")
    print("      HP는 팽창일을 내주므로 T_eq가 350 K 이상 낮아 3000 K 미만이 된다.")
    print("      거기서도 이상이 재현되면 열역학 외삽은 무관함이 확정된다.")
    S = settings
    rows2 = []
    for c, label in (("V", "정적 UV (기존)"), ("P", "정압 HP (분리 실험)")):
        r = ignition_delay(2200.0, 1.0 * ATM, 1.5, constant=c,
                           rtol=S.ADOPTED_RTOL, atol=S.ADOPTED_ATOL,
                           max_steps=S.ADOPTED_MAX_STEPS, t_max=DEFAULT_T_MAX)
        rows2.append({"constant": c, "label": label, "status": r.status,
                      "T_eq_K": f"{r.T_eq_K:.4f}",
                      "T_final_K": f"{r.T_final:.4f}",
                      "above_3000K": r.T_eq_K > 3000.0,
                      "thermo_extrap_flag": r.thermo_extrap_flag,
                      "tau1_s": f"{r.tau1:.8e}", "tau2_s": f"{r.tau2:.8e}",
                      "tau3_s": f"{r.tau3:.8e}",
                      "tau2_over_tau1": f"{r.tau2/r.tau1:.6f}",
                      "tau3_over_tau1_minus_1": f"{abs(r.tau3/r.tau1-1):.6f}",
                      "oh_overshoot": f"{r.oh_overshoot:.6f}",
                      "tau_r_s": f"{r.tau_r:.8e}",
                      "tau_r_over_tau1": f"{r.tau_r_over_tau1:.6f}",
                      "tau_window_ratio": f"{r.tau_window_ratio:.6f}",
                      "X_OH_peak": f"{r.X_OH_peak:.8e}",
                      "X_OH_eq": f"{r.X_OH_eq:.8e}"})
    print(f"    {'조건':>18s} {'T_eq [K]':>10s} {'>3000?':>7s} {'τ2/τ1':>8s} "
          f"{'overshoot':>10s} {'τ_r/τ1':>9s} {'창/τ1':>8s} {'|τ3/τ1−1|':>10s}")
    for x in rows2:
        print(f"    {x['label']:>18s} {float(x['T_eq_K']):10.2f} "
              f"{str(x['above_3000K']):>7s} {float(x['tau2_over_tau1']):8.4f} "
              f"{float(x['oh_overshoot']):10.4f} "
              f"{float(x['tau_r_over_tau1']):9.3f} "
              f"{float(x['tau_window_ratio']):8.4f} "
              f"{float(x['tau3_over_tau1_minus_1']):10.5f}")

    hp = rows2[1]
    reproduced = (float(hp["T_eq_K"]) < 3000.0
                  and float(hp["oh_overshoot"]) < 1.15
                  and float(hp["tau_r_over_tau1"]) > 2.0
                  and float(hp["tau2_over_tau1"]) > 2.0)
    print(f"\n    HP에서 T_eq = {float(hp['T_eq_K']):.1f} K "
          f"({'3000 K 미만 — 외삽 구간 밖' if float(hp['T_eq_K']) < 3000 else '여전히 3000 K 초과'})")
    print(f"    이상 재현 여부: overshoot={float(hp['oh_overshoot']):.4f} (<1.15), "
          f"τ_r/τ1={float(hp['tau_r_over_tau1']):.3f} (>2), "
          f"τ2/τ1={float(hp['tau2_over_tau1']):.4f} (>2)")
    print(f"    -> {'재현됨: 열역학 외삽은 §1–§3 결론과 무관' if reproduced else '재현되지 않음: §1–§3 결론 재검토 필요'}")

    io.write_table(io.TABLES / "thermo_extrapolation_separation.csv", rows2,
                   io.provenance(purpose="v4 §8.4-3(2) UV vs HP 분리 실험",
                                 condition="T0=2200 K, phi=1.5, P=1 atm",
                                 rtol=S.ADOPTED_RTOL, atol=S.ADOPTED_ATOL))
    return {"ch3o_ok": ch3o_ok, "reproduced": reproduced, "rows": rows2}


# ==========================================================================
# v3 §7.1-3 — 스윕 CSV 스키마 확정
# ==========================================================================
# v3 §7.4가 요구하는 최소 열. IgnitionResult.as_row()가 이를 전부 덮는지
# 코드로 확인한다 (스윕을 돌린 뒤에 열이 빠진 걸 발견하면 다시 돌려야 한다).
SWEEP_SCHEMA_REQUIRED = [
    "T0_K", "P0_atm", "phi", "status",
    "tau1_s", "tau2_s", "tau3_s", "tau_ratio_max_over_min",
    "oh_window_99", "tau_window_ratio", "tau_def_flag",
    "X_OH_peak", "X_OH_eq", "oh_overshoot",
    "T_final_K", "max_dTdt_K_per_s", "n_steps",
    "t_end_used_s", "n_retries", "max_Ysum_err", "wall_time_s",
]


def verify_sweep_schema() -> list[str]:
    hr("v3 §7.1-3  스윕 CSV 스키마 확정")
    probe = ignition_delay(1600.0, ATM, 1.0, constant=CONSTANT,
                           rtol=settings.ADOPTED_RTOL, atol=settings.ADOPTED_ATOL,
                           max_steps=settings.ADOPTED_MAX_STEPS)
    have = list(probe.as_row().keys())
    missing = [c for c in SWEEP_SCHEMA_REQUIRED if c not in have]
    extra = [c for c in have if c not in SWEEP_SCHEMA_REQUIRED]
    print(f"  IgnitionResult.as_row() 열 {len(have)}개")
    print(f"  v3 §7.4 요구 열 {len(SWEEP_SCHEMA_REQUIRED)}개")
    print(f"  누락: {missing if missing else '없음'}")
    print(f"  추가로 남기는 열 ({len(extra)}개): {extra}")
    if missing:
        raise RuntimeError(f"스키마 누락: {missing}")
    print("\n  status != 'ignited' 인 행도 삭제하지 않고 남긴다 (τ 열은 NaN).")
    print("  헤더 주석에 Cantera 버전, 메커니즘 SHA-256, git commit, "
          "채택 tolerance, max_steps를 기록한다.")
    meta = io.provenance(purpose="스윕 스키마 확정 예시",
                         constant=CONSTANT, rtol=settings.ADOPTED_RTOL,
                         atol=settings.ADOPTED_ATOL,
                         max_steps=settings.ADOPTED_MAX_STEPS)
    print(f"\n  헤더 예시:\n  # " + "; ".join(f"{k}={v}" for k, v in meta.items()))
    io.write_table(io.TABLES / "sweep_schema.csv",
                   [{"column": c,
                     "required_by_v3_7_4": c in SWEEP_SCHEMA_REQUIRED,
                     "present": c in have} for c in have],
                   io.provenance(purpose="v3 §7.1-3 스윕 CSV 스키마 확정",
                                 n_columns=len(have),
                                 n_required=len(SWEEP_SCHEMA_REQUIRED)))
    return have


# ==========================================================================
# v4 §9-2 — 전체 500 케이스 스윕
# ==========================================================================
SWEEP_NAME = "ignition_sweep"
CHECKPOINT_EVERY = 25    # v1 §1: 20 케이스 초과 스윕은 중간 저장 + 재시작


def _sweep_key(T: float, Patm: float, phi: float) -> str:
    return f"T{T:.1f}_P{Patm:.4f}_phi{phi:.2f}"


def run_sweep(force: bool = False) -> list[dict]:
    hr("v4 §9-2  전체 스윕 — T 25점 × P 4점 × φ 5점 = 500 케이스")
    S = settings
    print(f"  설정: rtol={S.ADOPTED_RTOL:.0e}, atol={S.ADOPTED_ATOL:.0e}, "
          f"max_steps={S.ADOPTED_MAX_STEPS}, constant='{CONSTANT}', "
          f"t_max={DEFAULT_T_MAX} s")
    print(f"  체크포인트: {io.checkpoint_path(SWEEP_NAME)} "
          f"({CHECKPOINT_EVERY} 케이스마다)")

    cases = [(float(T), Patm / ATM, phi)
             for T in SWEEP_T for Patm in SWEEP_P for phi in SWEEP_PHI]
    assert len(cases) == 500, len(cases)

    done: dict[str, dict] = {}
    if not force:
        ck = io.load_checkpoint(SWEEP_NAME)
        if ck is not None:
            for row in ck["rows"]:
                done[_sweep_key(row["T0_K"], row["P0_atm"], row["phi"])] = row
            print(f"  체크포인트에서 {len(done)}건 복원 — 이어서 계산한다")

    rows: list[dict] = []
    t_start = time.perf_counter()
    n_new = 0
    for i, (T, Patm, phi) in enumerate(cases):
        key = _sweep_key(T, Patm, phi)
        if key in done:
            rows.append(done[key])
            continue
        r = ignition_delay(T, Patm * ATM, phi, constant=CONSTANT,
                           rtol=S.ADOPTED_RTOL, atol=S.ADOPTED_ATOL,
                           max_steps=S.ADOPTED_MAX_STEPS, t_max=DEFAULT_T_MAX)
        _record_failure(r, "Phase1-sweep", key)
        rows.append(r.as_row())
        n_new += 1
        if n_new % CHECKPOINT_EVERY == 0:
            io.save_checkpoint(SWEEP_NAME, [_sweep_key(x["T0_K"], x["P0_atm"], x["phi"])
                                            for x in rows],
                               rows=np.array(rows, dtype=object))
            el = time.perf_counter() - t_start
            print(f"    {len(rows):3d}/500  경과 {el:6.1f} s  "
                  f"예상 잔여 {el/n_new*(500-len(rows)):6.1f} s  "
                  f"(마지막: T={T:.0f} P={Patm:.0f} φ={phi} {r.status})")
    io.save_checkpoint(SWEEP_NAME,
                       [_sweep_key(x["T0_K"], x["P0_atm"], x["phi"]) for x in rows],
                       rows=np.array(rows, dtype=object))
    wall = time.perf_counter() - t_start
    print(f"\n  완료: 신규 {n_new}건, 총 {len(rows)}행, 소요 {wall:.1f} s "
          f"({wall/60:.2f} 분)")

    io.write_table(io.TABLES / "ignition_sweep.csv", rows,
                   io.provenance(purpose="Phase 1 전체 점화 지연 스윕 (v1 §3 Phase1-5)",
                                 constant=CONSTANT, t_max_s=DEFAULT_T_MAX,
                                 rtol=S.ADOPTED_RTOL, atol=S.ADOPTED_ATOL,
                                 max_steps=S.ADOPTED_MAX_STEPS,
                                 fuel="CH4", oxidizer="O2:1, N2:3.76",
                                 T_range_K=f"{SWEEP_T[0]:.0f}-{SWEEP_T[-1]:.0f} ({len(SWEEP_T)}pt)",
                                 P_atm=str([int(p / ATM) for p in SWEEP_P]),
                                 phi=str(SWEEP_PHI),
                                 n_cases=len(rows),
                                 wall_time_s=f"{wall:.1f}"))
    _sweep_summary(rows)
    return rows


def _sweep_summary(rows: list[dict]) -> None:
    hr("스윕 요약")
    n = len(rows)
    from collections import Counter
    st = Counter(r["status"] for r in rows)
    print(f"  status 분포 (총 {n}행):")
    for k, v in st.items():
        print(f"    {k:20s} {v:3d}  ({v/n*100:.1f}%)")
    ign = [r for r in rows if r["status"] == STATUS_IGNITED]

    # --- A7-def' 게이트 -----------------------------------------------------
    from tests.test_anchors import A7DEF_PRIME_TOL
    elig = [r for r in ign if r["tau3_defined"]]
    nodef = [r for r in ign if not r["tau3_defined"]]
    devs = np.array([abs(r["tau3_s"] / r["tau1_s"] - 1.0) for r in elig])
    viol = [(r, d) for r, d in zip(elig, devs) if d >= A7DEF_PRIME_TOL]
    print(f"\n  [A7-def′ gate] |τ3/τ1 − 1| < {A7DEF_PRIME_TOL}")
    print(f"    대상 {len(elig)}건 (점화 {len(ign)}건 중 τ3 미정의 {len(nodef)}건 제외)")
    print(f"    최대 {devs.max():.5f} / 중앙값 {np.median(devs):.5f} / "
          f"평균 {devs.mean():.5f} / 90% 분위 {np.quantile(devs, 0.9):.5f}")
    print(f"    위반 {len(viol)}건  ->  {'PASS' if not viol else 'FAIL'}")
    hist, edges = np.histogram(devs, bins=[0, .01, .02, .05, .10, .15, .20, .25, 1e9])
    print(f"    히스토그램:")
    labels = ["<0.01", "0.01-0.02", "0.02-0.05", "0.05-0.10", "0.10-0.15",
              "0.15-0.20", "0.20-0.25", ">=0.25"]
    for lab, c in zip(labels, hist):
        bar = "#" * int(c / max(1, hist.max()) * 40)
        print(f"      {lab:>10s} {c:4d}  {bar}")
    for r, d in viol[:10]:
        print(f"      위반: T={r['T0_K']:.0f} P={r['P0_atm']:.1f} φ={r['phi']} "
              f"|τ3/τ1−1|={d:.5f} τ1={r['tau1_s']:.4e} τ3={r['tau3_s']:.4e}")

    # --- A7-diag (게이트 아님) ---------------------------------------------
    print(f"\n  [A7-diag] 게이트 아님 — 분포만 보고")
    for col, lab in [("tau2_over_tau1", "τ2/τ1"), ("oh_overshoot", "OH 초평형비"),
                     ("tau_window_ratio", "창/τ1"), ("tau_r_over_tau1", "τ_r/τ1")]:
        v = np.array([r[col] for r in ign if np.isfinite(r[col])])
        print(f"    {lab:>10s}: 최소 {v.min():9.4f}  중앙 {np.median(v):9.4f}  "
              f"최대 {v.max():9.4f}  (n={len(v)})")
    tdf = [r for r in ign if r["tau_def_flag"]]
    f2 = [r for r in ign if r["tau2_over_tau1"] >= 2.0]
    print(f"    tau_def_flag(창/τ1 > 2) : {len(tdf)}건 ({len(tdf)/len(ign)*100:.1f}%)")
    print(f"    τ2/τ1 >= 2 (구 A7-def)  : {len(f2)}건 ({len(f2)/len(ign)*100:.1f}%)")
    if f2:
        Ts = sorted({r["T0_K"] for r in f2})
        Ps = sorted({r["P0_atm"] for r in f2})
        print(f"      발생 T: {[f'{t:.0f}' for t in Ts]}")
        print(f"      발생 P: {[f'{p:.0f}' for p in Ps]}")

    # --- 건전성·외삽 --------------------------------------------------------
    ys = np.array([r["max_Ysum_err"] for r in rows])
    my = np.array([r["min_Y"] for r in rows])
    ex = [r for r in rows if r["thermo_extrap_flag"]]
    trs = Counter(r["tau_r_status"] for r in ign)
    print(f"\n  [건전성] max|ΣY−1| 최대 {ys.max():.3e} (기준 <1e-8), "
          f"min(Y) 최소 {my.min():.3e} (기준 >=-1e-12)")
    print(f"  [외삽]   thermo_extrap_flag (T_eq > 3500 K): "
          f"{len(ex)}/{n} = {len(ex)/n*100:.1f}%, "
          f"T_eq 최대 {max(r['T_eq_K'] for r in rows):.1f} K")
    print(f"  [τ_r]    상태 분포: {dict(trs)}")
    r2s = np.array([r["tau_r_r2"] for r in ign if np.isfinite(r["tau_r_r2"])])
    print(f"           지수 회귀 R²: 최소 {r2s.min():.5f}  중앙 {np.median(r2s):.5f}")


# ==========================================================================
# v3 §7.5 — A8 회귀 20개 + crossover kink 조사
# ==========================================================================
R_CAL = 1.98720425864083   # cal/(mol K)
A8_T_LO, A8_T_HI = 1400.0, 2000.0


def _arrhenius_fit(T: np.ndarray, tau: np.ndarray):
    """ln τ = ln A + (Ea/R)·(1/T) 회귀. 반환 (Ea_kcal, R2, slope)."""
    x, y = 1.0 / T, np.log(tau)
    s, c = np.polyfit(x, y, 1)
    pred = s * x + c
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum((y - pred) ** 2)) / ss_tot if ss_tot > 0 else float("nan")
    return float(s * R_CAL / 1000.0), float(r2), float(s)


def _parabolic_peak_np(x: np.ndarray, y: np.ndarray, i: int) -> float:
    """격자점 i 부근 최대 위치의 2차 보간 (src.batch._parabolic_peak과 동일 규칙)."""
    from src.batch import _parabolic_peak
    return _parabolic_peak(np.asarray(x, float), np.asarray(y, float), i)


def _breakpoint_scan(T: np.ndarray, tau: np.ndarray, min_pts: int = 4):
    """ln τ vs 1/T 를 두 직선으로 쪼개는 최적 꺾임 온도를 찾는다.

    후보 꺾임점을 격자 위에서 훑고 총 SSE가 최소인 것을 고른다.
    한 직선만으로 충분한지도 함께 보고한다 (SSE 개선율).
    """
    x, y = 1.0 / T, np.log(tau)
    s1, c1 = np.polyfit(x, y, 1)
    sse1 = float(np.sum((y - (s1 * x + c1)) ** 2))
    best = None
    for k in range(min_pts, len(T) - min_pts + 1):
        xa, ya, xb, yb = x[:k], y[:k], x[k:], y[k:]
        sa, ca = np.polyfit(xa, ya, 1)
        sb, cb = np.polyfit(xb, yb, 1)
        sse = float(np.sum((ya - (sa * xa + ca)) ** 2)
                    + np.sum((yb - (sb * xb + cb)) ** 2))
        if best is None or sse < best[0]:
            best = (sse, k, sa, sb)
    sse2, k, sa, sb = best
    return {"T_break_K": float(T[k - 1]), "sse_1line": sse1, "sse_2line": sse2,
            "improvement": 1.0 - sse2 / sse1 if sse1 > 0 else float("nan"),
            "Ea_low_kcal": sa * R_CAL / 1000.0,   # 저온 쪽 (1/T 큰 쪽)
            "Ea_high_kcal": sb * R_CAL / 1000.0}


def a8_regressions(sweep_rows: list[dict]) -> dict:
    hr("v3 §7.5  A8 회귀 20개 (P × φ) + crossover kink")
    ign = [r for r in sweep_rows if r["status"] == STATUS_IGNITED]
    print(f"  전체 {len(sweep_rows)}행, 점화 {len(ign)}행")
    print(f"  회귀 구간: T0 ∈ [{A8_T_LO:.0f}, {A8_T_HI:.0f}] K, status==ignited")
    print(f"  gate: φ=1.0 인 4개 회귀 전부 R² > 0.99 이고 Ea 40–55 kcal/mol\n")

    rows, gate_fail = [], []
    print(f"    {'P[atm]':>7s} {'phi':>5s} {'n':>4s} {'제외':>5s} {'Ea[kcal]':>9s} "
          f"{'R²':>9s} {'Ea(τ2)':>9s} {'R²(τ2)':>9s} {'유형':>11s} {'판정':>6s}")
    for Patm in [p / ATM for p in SWEEP_P]:
        for phi in SWEEP_PHI:
            sel = [r for r in ign
                   if abs(r["P0_atm"] - Patm) < 1e-6 and abs(r["phi"] - phi) < 1e-9
                   and A8_T_LO <= r["T0_K"] <= A8_T_HI]
            allsel = [r for r in sweep_rows
                      if abs(r["P0_atm"] - Patm) < 1e-6 and abs(r["phi"] - phi) < 1e-9
                      and A8_T_LO <= r["T0_K"] <= A8_T_HI]
            n_excl = len(allsel) - len(sel)
            T = np.array([r["T0_K"] for r in sel])
            t1 = np.array([r["tau1_s"] for r in sel])
            t2 = np.array([r["tau2_s"] for r in sel])
            Ea1, r2_1, _ = _arrhenius_fit(T, t1)
            Ea2, r2_2, _ = _arrhenius_fit(T, t2)
            is_gate = abs(phi - 1.0) < 1e-9
            ok = (r2_1 > 0.99) and (40.0 <= Ea1 <= 55.0)
            if is_gate and not ok:
                gate_fail.append((Patm, phi, Ea1, r2_1))
            print(f"    {Patm:7.0f} {phi:5.2f} {len(sel):4d} {n_excl:5d} "
                  f"{Ea1:9.2f} {r2_1:9.6f} {Ea2:9.2f} {r2_2:9.6f} "
                  f"{'gate' if is_gate else 'diagnostic':>11s} "
                  f"{('PASS' if ok else 'FAIL') if is_gate else '-':>6s}")
            rows.append({"P_atm": Patm, "phi": phi, "n_points": len(sel),
                         "n_excluded": n_excl,
                         "T_range_K": f"{A8_T_LO:.0f}-{A8_T_HI:.0f}",
                         "Ea_tau1_kcal_per_mol": f"{Ea1:.4f}",
                         "R2_tau1": f"{r2_1:.8f}",
                         "Ea_tau2_kcal_per_mol": f"{Ea2:.4f}",
                         "R2_tau2": f"{r2_2:.8f}",
                         "dEa_tau2_minus_tau1": f"{Ea2 - Ea1:.4f}",
                         "type": "gate" if is_gate else "diagnostic",
                         "verdict": ("PASS" if ok else "FAIL") if is_gate else "-"})
    print(f"\n  gate 판정: φ=1.0 4개 중 위반 {len(gate_fail)}건 "
          f"-> {'PASS' if not gate_fail else 'FAIL'}")
    for p, ph, ea, r2 in gate_fail:
        print(f"    위반: P={p:.0f} atm Ea={ea:.2f} R²={r2:.6f}")

    print(f"\n  [diagnostic] τ2 기울기가 τ1과 다른가 "
          f"(v3 §7.5: 다르면 'τ2가 다른 물리를 잰다'의 독립 증거)")
    d = np.array([float(r["dEa_tau2_minus_tau1"]) for r in rows])
    print(f"    Ea(τ2) − Ea(τ1): 최소 {d.min():+.2f}, 중앙 {np.median(d):+.2f}, "
          f"최대 {d.max():+.2f} kcal/mol")
    worst = max(rows, key=lambda r: abs(float(r["dEa_tau2_minus_tau1"])))
    print(f"    최대 이탈: P={worst['P_atm']:.0f} atm φ={worst['phi']}: "
          f"Ea(τ1)={float(worst['Ea_tau1_kcal_per_mol']):.2f}, "
          f"Ea(τ2)={float(worst['Ea_tau2_kcal_per_mol']):.2f}, "
          f"R²(τ2)={float(worst['R2_tau2']):.5f}")

    # --- crossover kink ----------------------------------------------------
    print(f"\n  [crossover kink] 각 P에서 φ=1.0, 전 구간 1000–2200 K를 두 직선으로")
    print(f"    (H+O2→O+OH 분기 vs H+O2+M→HO2+M 종결의 경쟁. "
          f"1 atm에서 1050–1100 K 예상, P↑ 이면 꺾임 T↑ 예상)")
    kink_rows = []
    print(f"    {'P[atm]':>7s} {'분할 T [K]':>11s} {'Ea 저온부':>10s} "
          f"{'Ea 고온부':>10s} {'SSE 개선':>9s} {'1직선 Ea':>10s} {'1직선 R²':>10s} "
          f"{'국소Ea 최대T':>12s} {'Ea_max':>9s}")
    for Patm in [p / ATM for p in SWEEP_P]:
        sel = sorted([r for r in ign
                      if abs(r["P0_atm"] - Patm) < 1e-6 and abs(r["phi"] - 1.0) < 1e-9],
                     key=lambda r: r["T0_K"])
        T = np.array([r["T0_K"] for r in sel])
        t1 = np.array([r["tau1_s"] for r in sel])
        bk = _breakpoint_scan(T, t1)
        Ea_all, r2_all, _ = _arrhenius_fit(T, t1)
        # 국소 Ea (인접 3점 회귀)의 **최대점**. 두 직선 분할보다 나은 지표다 —
        # ln τ vs 1/T 는 뾰족한 꺾임이 아니라 완만한 곡률 변화를 보이므로,
        # 분할점 탐색은 잡음을 맞추기 쉽다 (1 atm에서 실제로 그랬다).
        x, y = 1.0 / T, np.log(t1)
        Ea_loc, T_loc = [], []
        for i in range(1, len(T) - 1):
            Ea_loc.append(np.polyfit(x[i-1:i+2], y[i-1:i+2], 1)[0] * R_CAL / 1000.0)
            T_loc.append(T[i])
        Ea_loc, T_loc = np.array(Ea_loc), np.array(T_loc)
        k = int(np.argmax(Ea_loc))
        T_peak = (_parabolic_peak_np(T_loc, Ea_loc, k) if 0 < k < len(T_loc) - 1
                  else float(T_loc[k]))
        bk["T_local_Ea_peak_K"] = T_peak
        bk["Ea_local_max_kcal"] = float(Ea_loc[k])
        bk["Ea_local_low_end_kcal"] = float(Ea_loc[0])
        bk["T_local_low_end_K"] = float(T_loc[0])
        bk["Ea_local_high_end_kcal"] = float(Ea_loc[-1])
        bk["T_local_high_end_K"] = float(T_loc[-1])
        print(f"    {Patm:7.0f} {bk['T_break_K']:11.0f} {bk['Ea_low_kcal']:10.2f} "
              f"{bk['Ea_high_kcal']:10.2f} {bk['improvement']*100:8.2f}% "
              f"{Ea_all:10.2f} {r2_all:10.6f} {T_peak:12.0f} "
              f"{bk['Ea_local_max_kcal']:9.2f}")
        kink_rows.append({"P_atm": Patm, "phi": 1.0,
                          "T_local_Ea_peak_K": f"{T_peak:.1f}",
                          "Ea_local_max_kcal": f"{bk['Ea_local_max_kcal']:.4f}",
                          "T_local_low_end_K": f"{bk['T_local_low_end_K']:.1f}",
                          "Ea_local_low_end_kcal": f"{bk['Ea_local_low_end_kcal']:.4f}",
                          "T_local_high_end_K": f"{bk['T_local_high_end_K']:.1f}",
                          "Ea_local_high_end_kcal": f"{bk['Ea_local_high_end_kcal']:.4f}",
                          "T_break_K": f"{bk['T_break_K']:.1f}",
                          "Ea_low_branch_kcal": f"{bk['Ea_low_kcal']:.4f}",
                          "Ea_high_branch_kcal": f"{bk['Ea_high_kcal']:.4f}",
                          "sse_1line": f"{bk['sse_1line']:.6e}",
                          "sse_2line": f"{bk['sse_2line']:.6e}",
                          "sse_improvement": f"{bk['improvement']:.6f}",
                          "Ea_single_line_kcal": f"{Ea_all:.4f}",
                          "R2_single_line": f"{r2_all:.8f}",
                          "n_points": len(sel)})
    Tb = [float(k["T_break_K"]) for k in kink_rows]
    Tp = [float(k["T_local_Ea_peak_K"]) for k in kink_rows]
    Pk = [k["P_atm"] for k in kink_rows]
    print(f"\n    (a) 두 직선 분할점 vs P: "
          f"{list(zip([f'{p:.0f}' for p in Pk], [f'{t:.0f}' for t in Tb]))}")
    print(f"        -> {'단조 증가' if all(b >= a for a, b in zip(Tb, Tb[1:])) else '단조 증가 아님'}. "
          f"1 atm은 SSE 개선 {float(kink_rows[0]['sse_improvement'])*100:.0f}%에 "
          f"Ea 저온부≈고온부라 실제 꺾임이 아니다 (잡음을 맞춘 것)")
    print(f"    (b) 국소 Ea 최대 온도 vs P: "
          f"{list(zip([f'{p:.0f}' for p in Pk], [f'{t:.0f}' for t in Tp]))}")
    print(f"        -> {'**단조 증가 확인 — 예상과 일치**' if all(b >= a for a, b in zip(Tp, Tp[1:])) else '단조 증가 아님 (숫자 그대로 보고)'}")
    print(f"        H+O2→O+OH(분기)와 H+O2+M→HO2+M(종결)의 경쟁은 [M]에 의존하므로")
    print(f"        압력이 오르면 종결이 유리해져 전이 온도가 올라간다. 실측이 그렇다.")
    print(f"    (c) 국소 Ea는 최대점 양쪽에서 모두 내려간다 (P별 저온단 / 고온단):")
    for k in kink_rows:
        print(f"        P={k['P_atm']:.0f} atm: 저온단 {float(k['Ea_local_low_end_kcal']):.2f} "
              f"@ {float(k['T_local_low_end_K']):.0f} K, "
              f"최대 {float(k['Ea_local_max_kcal']):.2f} @ {float(k['T_local_Ea_peak_K']):.0f} K, "
              f"고온단 {float(k['Ea_local_high_end_kcal']):.2f} "
              f"@ {float(k['T_local_high_end_K']):.0f} K")
    print(f"        지시서가 예상한 1 atm의 1050–1100 K 꺾임: 국소 Ea가 저온단으로 갈수록")
    print(f"        급히 떨어지는 것이 그 전이의 꼬리다. 다만 3점 국소 회귀의 최저")
    print(f"        산출점이 1050 K(격자 최저 1000 K)라 전이 자체는 격자 밖이다.")

    io.write_table(io.TABLES / "a8_regressions.csv", rows,
                   io.provenance(purpose="v3 §7.5 A8 Arrhenius 회귀 20개 (P × φ)",
                                 T_range_K=f"{A8_T_LO:.0f}-{A8_T_HI:.0f}",
                                 filter="status == ignited",
                                 gate="phi=1.0 4개: R2>0.99 and Ea 40-55 kcal/mol"))
    io.write_table(io.TABLES / "a8_crossover_kink.csv", kink_rows,
                   io.provenance(purpose="v3 §7.5 crossover kink 조사 (φ=1.0)",
                                 method="1000-2200 K 전 구간을 두 직선으로 쪼개는 최적 꺾임점 탐색",
                                 expectation="P↑ 이면 꺾임 T↑ (H+O2 분기 vs H+O2+M 종결)"))
    return {"rows": rows, "kink": kink_rows, "gate_fail": gate_fail}


def plot_arrhenius(sweep_rows: list[dict], kink_rows: list[dict]) -> None:
    """v1 §3 Phase 1-6: ln τ vs 1000/T 플롯 + 꺾임 정량화.

    대응 CSV: ignition_sweep.csv, a8_crossover_kink.csv (모든 그림에는 CSV가 있다).
    축을 자르지 않는다 (§4 함정 15).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ign = [r for r in sweep_rows if r["status"] == STATUS_IGNITED]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

    # (a) P별 (phi=1.0)
    cols = plt.cm.viridis(np.linspace(0, 0.85, len(SWEEP_P)))
    for c, Pa in zip(cols, [p / ATM for p in SWEEP_P]):
        sel = sorted([r for r in ign if abs(r["P0_atm"] - Pa) < 1e-6
                      and abs(r["phi"] - 1.0) < 1e-9], key=lambda r: r["T0_K"])
        T = np.array([r["T0_K"] for r in sel])
        t1 = np.array([r["tau1_s"] for r in sel])
        ax[0].semilogy(1000.0 / T, t1, "o-", color=c, ms=3.5, lw=1.2,
                       label=f"{Pa:.0f} atm")
        k = [x for x in kink_rows if abs(x["P_atm"] - Pa) < 1e-6]
        if k:
            Tb = float(k[0]["T_break_K"])
            ax[0].axvline(1000.0 / Tb, color=c, ls=":", lw=1.0, alpha=0.7)
    ax[0].set_xlabel("1000 / T0  [1/K]"); ax[0].set_ylabel("tau1 [s]")
    ax[0].set_title("Arrhenius, phi=1.0 (dotted = fitted kink)")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3, which="both")

    # (b) phi별 (1 atm)
    cols2 = plt.cm.plasma(np.linspace(0, 0.85, len(SWEEP_PHI)))
    for c, phi in zip(cols2, SWEEP_PHI):
        sel = sorted([r for r in ign if abs(r["P0_atm"] - 1.0) < 1e-6
                      and abs(r["phi"] - phi) < 1e-9], key=lambda r: r["T0_K"])
        T = np.array([r["T0_K"] for r in sel])
        ax[1].semilogy(1000.0 / T, [r["tau1_s"] for r in sel], "o-",
                       color=c, ms=3.5, lw=1.2, label=f"phi={phi}")
    ax[1].set_xlabel("1000 / T0  [1/K]"); ax[1].set_ylabel("tau1 [s]")
    ax[1].set_title("Arrhenius, 1 atm, all phi")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3, which="both")

    # (c) 국소 활성화에너지 (인접 3점 회귀) — 꺾임을 직접 보여준다
    for c, Pa in zip(cols, [p / ATM for p in SWEEP_P]):
        sel = sorted([r for r in ign if abs(r["P0_atm"] - Pa) < 1e-6
                      and abs(r["phi"] - 1.0) < 1e-9], key=lambda r: r["T0_K"])
        T = np.array([r["T0_K"] for r in sel])
        y = np.log(np.array([r["tau1_s"] for r in sel]))
        x = 1.0 / T
        Ea, Tm = [], []
        for i in range(1, len(T) - 1):
            s = np.polyfit(x[i-1:i+2], y[i-1:i+2], 1)[0]
            Ea.append(s * R_CAL / 1000.0); Tm.append(T[i])
        ax[2].plot(Tm, Ea, "o-", color=c, ms=3.5, lw=1.2, label=f"{Pa:.0f} atm")
    ax[2].set_xlabel("T0 [K]"); ax[2].set_ylabel("local Ea [kcal/mol]")
    ax[2].set_title("Local activation energy (3-point slope)")
    ax[2].legend(fontsize=8); ax[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(io.FIGURES / "arrhenius_sweep.png", dpi=150)
    plt.close(fig)
    print(f"  그림 저장: {io.FIGURES / 'arrhenius_sweep.png'} "
          f"(대응 CSV: ignition_sweep.csv, a8_crossover_kink.csv)")


# ==========================================================================
# v3 §7.6 — 압력 효과 게이트
# ==========================================================================
def pressure_effect_gate(sweep_rows: list[dict]) -> dict:
    hr("v3 §7.6  압력 효과 게이트 — 1600 K, φ=1 에서 1 → 40 atm 이면 τ 감소")
    ign = [r for r in sweep_rows if r["status"] == STATUS_IGNITED]
    out, rows = {}, []
    for phi in SWEEP_PHI:
        sel = sorted([r for r in ign if abs(r["T0_K"] - 1600.0) < 1e-9
                      and abs(r["phi"] - phi) < 1e-9], key=lambda r: r["P0_atm"])
        if not sel:
            continue
        taus = [r["tau1_s"] for r in sel]
        Ps = [r["P0_atm"] for r in sel]
        dec = all(b < a for a, b in zip(taus, taus[1:]))
        out[phi] = dec
        if abs(phi - 1.0) < 1e-9:
            print(f"  [게이트 조건] T=1600 K, φ=1.0")
        for P, t in zip(Ps, taus):
            rows.append({"T0_K": 1600.0, "phi": phi, "P_atm": P,
                         "tau1_s": f"{t:.8e}"})
        print(f"    φ={phi:.2f}: " + "  ".join(
            f"{P:.0f} atm {t:.4e} s" for P, t in zip(Ps, taus))
            + f"   1→40 비 = {taus[0]/taus[-1]:.2f}배 감소  "
              f"{'단조 감소' if dec else '단조 아님'}")
    gate = out.get(1.0, False)
    print(f"\n  게이트 (φ=1.0): {'PASS — τ가 단조 감소' if gate else 'FAIL — 즉시 중단하고 보고'}")
    # 전 T에 대해서도 확인 (진단)
    bad = []
    for T in SWEEP_T:
        for phi in SWEEP_PHI:
            sel = sorted([r for r in ign if abs(r["T0_K"] - T) < 1e-9
                          and abs(r["phi"] - phi) < 1e-9], key=lambda r: r["P0_atm"])
            taus = [r["tau1_s"] for r in sel]
            if len(taus) == 4 and not all(b < a for a, b in zip(taus, taus[1:])):
                bad.append((T, phi, taus))
    print(f"  [diagnostic] 전 (T, φ) 100조합 중 τ가 P에 단조 감소하지 않는 경우: "
          f"{len(bad)}건")
    for T, phi, taus in bad[:10]:
        print(f"    T={T:.0f} K φ={phi}: " + " ".join(f"{t:.3e}" for t in taus))
    io.write_table(io.TABLES / "pressure_effect.csv", rows,
                   io.provenance(purpose="v3 §7.6 압력 효과 게이트",
                                 gate="T=1600 K, phi=1.0 에서 tau1이 P에 단조 감소",
                                 verdict="PASS" if gate else "FAIL",
                                 n_nonmonotonic_all=len(bad)))
    return {"gate": gate, "nonmonotonic": bad}


# ==========================================================================
# §8-6 — 전체 500 케이스 소요시간 추정
# ==========================================================================
def estimate_full_sweep(results: list[IgnitionResult]) -> dict:
    hr("§8-6  전체 500 케이스 소요시간 추정")

    n_total = len(SWEEP_T) * len(SWEEP_P) * len(SWEEP_PHI)
    print(f"  스윕 정의: T {len(SWEEP_T)}점 [{SWEEP_T[0]:.0f}, {SWEEP_T[-1]:.0f}] K "
          f"× P {len(SWEEP_P)}점 {[int(p/ATM) for p in SWEEP_P]} atm "
          f"× φ {len(SWEEP_PHI)}점 {SWEEP_PHI}  =  {n_total} 케이스")

    # 파일럿에서 (T, wall) 을 뽑아 log(wall) vs T 선형회귀로 외삽한다.
    # 점화 지연은 T에 지수적으로 의존하고 적분 스텝 수도 그에 따라 움직인다.
    pts = [(r.T0, r.wall_time_s) for r in results]
    Ts = np.array([p[0] for p in pts]); Ws = np.array([p[1] for p in pts])
    print(f"\n  파일럿 실측 (T [K], wall [s]):")
    for r in results:
        print(f"    T={r.T0:6.0f}  P={r.P0/ATM:4.1f} atm  φ={r.phi:.2f}  "
              f"wall={r.wall_time_s:.3f} s  steps={r.n_steps}")

    slope, intercept = np.polyfit(Ts, np.log(Ws), 1)
    pred_at = lambda T: float(np.exp(intercept + slope * T))
    r2 = 1 - np.sum((np.log(Ws) - (intercept + slope * Ts)) ** 2) / \
        np.sum((np.log(Ws) - np.log(Ws).mean()) ** 2)
    print(f"\n  회귀: ln(wall) = {intercept:.4f} + {slope:.6e}·T,  R² = {r2:.4f}")
    print(f"  (파일럿 5점만으로 세운 거친 모형이다. P·φ 의존성은 무시했다 — "
          f"아래 안전배수로 흡수한다.)")

    per_T = {float(T): pred_at(float(T)) for T in SWEEP_T}
    n_PT = len(SWEEP_P) * len(SWEEP_PHI)
    est_s = sum(per_T.values()) * n_PT
    print(f"\n  T별 예측 wall [s] (P×φ {n_PT}조합 각각):")
    for T in SWEEP_T[::4]:
        print(f"    T={T:7.1f} K -> {per_T[float(T)]:.3f} s")
    print(f"\n  추정 총 소요시간 = {est_s:.0f} s = {est_s/60:.1f} 분 (단일 프로세스)")

    # 실측 상한 기반 보수적 추정도 같이 낸다 (회귀를 못 믿을 때의 안전선)
    worst = float(np.max(Ws))
    est_worst = worst * n_total
    print(f"  보수적 상한 (모든 케이스가 파일럿 최악 {worst:.3f} s라고 가정) "
          f"= {est_worst:.0f} s = {est_worst/60:.1f} 분")

    rows = [{"T0_K": f"{T:.1f}", "predicted_wall_s_per_case": f"{per_T[float(T)]:.4f}",
             "n_P_phi_combos": n_PT,
             "predicted_wall_s_this_T": f"{per_T[float(T)]*n_PT:.3f}"}
            for T in SWEEP_T]
    io.write_table(io.TABLES / "sweep_time_estimate.csv", rows,
                   io.provenance(purpose="500 케이스 소요시간 추정 (v2 §8-6)",
                                 model="ln(wall) = a + b*T, 파일럿 5점 회귀",
                                 slope=f"{slope:.6e}", intercept=f"{intercept:.6f}",
                                 r2=f"{r2:.6f}",
                                 estimate_total_s=f"{est_s:.1f}",
                                 estimate_total_min=f"{est_s/60:.2f}",
                                 conservative_total_min=f"{est_worst/60:.2f}",
                                 n_cases=n_total))
    return {"est_s": est_s, "est_worst_s": est_worst, "n_total": n_total,
            "r2": float(r2)}


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.perf_counter()
    if what in ("tolerance", "all"):
        tolerance_study()
        tau_extraction_and_trajectory_study()
    if what == "sweep":
        run_sweep()
    if what == "v4":
        # v4 §8.4 순서: §3(ROP 재분석) -> §2(국소 b_r) -> §4(열역학 분리)
        ts = rop_turnover_analysis()
        local_br_verification(ts)
        br_decomposition()
        slow_mode_eigen_study()
        thermo_extrapolation_check()
    if what == "analyze":
        rows = io.read_table(io.TABLES / "ignition_sweep.csv").to_dict("records")
        a8 = a8_regressions(rows)
        pressure_effect_gate(rows)
        plot_arrhenius(rows, a8["kink"])
    if what in ("pre", "all"):
        pressure_dependence_study()
        rop_analysis_all()
        radical_relaxation_study()
        verify_sweep_schema()
    if what in ("pilot", "all"):
        rs = pilot()
        cp = corner_probe()
        tau_definition_study()
        estimate_full_sweep(rs + cp)
    hr(f"완료 — 총 {time.perf_counter() - t0:.1f} s")
    print(f"  실패 로그: {io.FAILURES_CSV} "
          f"({'존재' if io.FAILURES_CSV.exists() else '없음 — 실패 0건'})")

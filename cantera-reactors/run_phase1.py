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


def _oh_relaxation(T: float, Patm: float, phi: float):
    """피크 이후 (X_OH - X_OH_eq)의 지수 감쇠 시간상수 τ_r 를 회귀로 구한다.

    반환: (tau_r, r2, peak, x_eq, overshoot, t_mid, W99)
    """
    from src.mech import make_gas
    S = settings
    P = Patm * ATM
    eq = make_gas(T, P, phi); eq.equilibrate("UV")
    i_oh = eq.species_index("OH")
    x_eq = float(eq.X[i_oh])

    g = make_gas(T, P, phi)
    r = ct.IdealGasReactor(g, energy="on", clone=True)
    net = ct.ReactorNet([r]); net.rtol, net.atol = S.ADOPTED_RTOL, S.ADOPTED_ATOL
    ts, ohs = [0.0], [float(r.phase.X[i_oh])]
    oh_max, k_max, done = ohs[0], 0, False
    while net.time < 10.0:
        net.step()
        ts.append(net.time); ohs.append(float(r.phase.X[i_oh]))
        if ohs[-1] > oh_max:
            oh_max, k_max = ohs[-1], len(ohs) - 1
        # 피크 뒤 진폭이 10%까지 줄면 충분하다
        elif len(ohs) - 1 > k_max and oh_max > x_eq:
            if (ohs[-1] - x_eq) < 0.10 * (oh_max - x_eq):
                done = True
        if done:
            break
    ts_a, ohs_a = np.array(ts), np.array(ohs)
    k = int(np.argmax(ohs_a))
    pk = float(ohs_a[k])
    amp = pk - x_eq
    if amp <= 0:
        return (float("nan"),) * 7
    # 감쇠 구간에서 정규화 진폭이 RELAX_BAND 안인 점만 회귀
    tail_t, tail_y = ts_a[k:], ohs_a[k:]
    norm = (tail_y - x_eq) / amp
    m = (norm >= RELAX_BAND[0]) & (norm <= RELAX_BAND[1]) & (norm > 0)
    if m.sum() < 5:
        return (float("nan"),) * 7
    s, c = np.polyfit(tail_t[m], np.log(norm[m]), 1)
    pred = s * tail_t[m] + c
    ly = np.log(norm[m])
    r2 = 1 - float(np.sum((ly - pred) ** 2)) / float(np.sum((ly - ly.mean()) ** 2))
    tau_r = -1.0 / s
    # 진폭이 절반으로 준 시각 (ROP 평가점)
    after = np.nonzero(norm <= 0.5)[0]
    t_mid = float(tail_t[after[0]]) if after.size else float("nan")
    from src.batch import _level_window
    W99 = _level_window(ts_a, ohs_a, 0.99 * pk)
    return tau_r, r2, pk, x_eq, pk / x_eq, t_mid, W99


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

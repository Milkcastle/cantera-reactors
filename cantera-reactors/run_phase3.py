"""Phase 3 드라이버 (지시서 v17) — PFR 두 정식화 + N단 CSTR.

실행:
    python run_phase3.py pilot    # v17 §7-1, §7-2: 구현 확인 + §6 파일럿 + 시간 추정

**§6 파일럿 게이트를 넘어가지 않는다.** P3-G1 ~ G8, D1 ~ D3 은 파일럿 보고
승인 후에 실행한다 (v17 §7-3 이후). 이 스크립트의 pilot 은 게이트를 판정하지
않는다 — 파일럿이 덤으로 내는 숫자(T_exit 등)는 **미리보기**로만 표시한다.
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

from src import io_utils as io
from src import pfr
from src import settings
from src.mech import make_gas

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# 운전 조건 (v17 §3.4)
# --------------------------------------------------------------------------
T_IN = 1600.0            # K
P = ct.one_atm           # Pa
PHI = 1.0
TAU_TOTAL = 5.0e-3       # s  (약 10 τ₁;  τ₁(1600 K, 정적) = 4.42e-04 s)
G = 1.0                  # kg/(m^2 s)
ATOL_T0 = 1e-6           # K     (v17 §3.1 시작값 — 수렴 연구로 확정 예정)
ATOL_Y0 = 1e-18          # -
ATOL_t0 = 1e-15          # s
RTOL = settings.ADOPTED_RTOL
L_FILE = io.TABLES / "phase3_L.json"
PILOT_N = [10, 100, 1000]
FULL_N = [100, 200, 400, 800, 1600]

SCR = Path(__file__).resolve().parent


def hr(t: str) -> None:
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78, flush=True)


def inlet():
    g = make_gas(T_IN, P, PHI)
    return g


def meta(**kw):
    m = io.provenance(T_in=f"{T_IN} K", P=f"{P} Pa", phi=PHI,
                      tau_total=f"{TAU_TOTAL} s", G=f"{G} kg/m2/s",
                      rtol=RTOL, atol_T=ATOL_T0, atol_Y=ATOL_Y0,
                      atol_t=ATOL_t0)
    if L_FILE.exists():
        m["L"] = f"{json.loads(L_FILE.read_text())['L_m']:.10e} m"
    m.update(kw)
    return m


def elem_check(names_Y_pairs, gas: ct.Solution, Y0: np.ndarray):
    """표준 규칙 §5-5 혼합 형태 원소 검사. 반환 (max 여유비, max 절대편차)."""
    gas.set_unnormalized_mass_fractions(Y0); gas.TP = T_IN, P
    z0 = {e: gas.elemental_mass_fraction(e) for e in gas.element_names}
    present = {e: v for e, v in z0.items() if v > 1e-12}
    worst = 0.0; absmax = 0.0
    for T, Y in names_Y_pairs:
        gas.set_unnormalized_mass_fractions(Y); gas.TP = T, P
        for e, v0 in present.items():
            d = abs(gas.elemental_mass_fraction(e) - v0)
            absmax = max(absmax, d)
            worst = max(worst, d / (settings.ELEM_ATOL + settings.ELEM_RTOL * v0))
    return worst, absmax, sorted(set(z0) - set(present))


# ==========================================================================
# 파일럿 1 — z 도메인 (L 결정 → 고정 L 로 1회)
# ==========================================================================
# 규율 ⑦ (비게이트 조사) — 파일럿
#  (a) 목적: 비용·거동 확인과 L 확정. 게이트 판정을 하지 않는다.
#  (b) 종료 조건: 아래 항목을 한 번씩 측정하면 끝. 이상 거동이 보이면 고치지
#      않고 보고한다.
#  (c) 도구 한계: ρu = G 검사는 이 정식화에서 u 를 G/ρ 로 정의하므로 **항등식**
#      이다 (규율 ⑤). 비자명한 판정으로 ΣY 표류(= Σ ω̇M = 0 의 수치 보존)와
#      공적분 t(z) 의 기울기에서 얻은 u = 1/(dt/dz) 대 G/ρ(T,Y) 를 함께 낸다.
def pilot_z():
    hr("파일럿 1 — z 도메인 PFR (scipy Radau, atol 배열)")
    g = inlet()
    Y0 = np.array(g.Y)
    ns = g.n_species
    print(f"  유입: T={T_IN} K, P={P} Pa, phi={PHI}, G={G} kg/(m^2 s), "
          f"ρ_in={g.density:.6e} kg/m^3, u_in={G/g.density:.6e} m/s")
    print(f"  atol 배열: T {ATOL_T0:.0e} K | Y {ATOL_Y0:.0e} x{ns} | t {ATOL_t0:.0e} s;"
          f"  rtol {RTOL:.0e}")

    # (1) L 결정 — t(z) = τ_total 종료 이벤트. 이후 고정 (§5 함정 6).
    z_guess = 1.0
    r0 = pfr.integrate_pfr_z(T_IN, P, Y0, G, z_guess, rtol=RTOL,
                             atol_T=ATOL_T0, atol_Y=ATOL_Y0, atol_t=ATOL_t0,
                             t_target=TAU_TOTAL, dense=False)
    L = r0.z_event
    if not np.isfinite(L):
        raise RuntimeError(f"L 결정 실패: {r0.message}")
    print(f"  [L 결정] 이벤트 t(z)=τ_total 위치 L = {L:.10e} m "
          f"(벽시계 {r0.wall_time_s:.2f} s, status={r0.status}: {r0.message})")
    if L_FILE.exists():
        Lold = json.loads(L_FILE.read_text())["L_m"]
        print(f"  !! 기존 L 파일 발견: {Lold:.10e} m — 덮어쓰지 않고 기존값을 쓴다 (함정 6)")
        L = Lold
    else:
        L_FILE.write_text(json.dumps({
            "L_m": L, "tau_total_s": TAU_TOTAL, "G_kg_m2_s": G, "T_in_K": T_IN,
            "P_Pa": P, "phi": PHI, "rtol": RTOL, "atol_T": ATOL_T0,
            "atol_Y": ATOL_Y0, "atol_t": ATOL_t0,
            "determined": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "note": "v17 §3.4: 사전 1회 실행으로 결정, 이후 고정",
        }, indent=2), encoding="utf-8")

    # (2) 고정 L 로 1회
    r = pfr.integrate_pfr_z(T_IN, P, Y0, G, L, rtol=RTOL, atol_T=ATOL_T0,
                            atol_Y=ATOL_Y0, atol_t=ATOL_t0, dense=True)
    t_L = r.t[-1]
    gdev = np.max(np.abs(r.G_check - G)) / G
    sumY = np.abs(r.Y.sum(axis=1) - 1.0)
    # 비자명 검사: 공적분된 t(z) 의 기울기 → u
    # OdeSolution 은 도함수를 직접 주지 않으므로 RHS 로 평가하지 않고
    # t(z) 표본의 PCHIP 기울기를 쓴다 (RHS 를 쓰면 다시 항등식이 된다).
    from scipy.interpolate import PchipInterpolator
    dtdz = PchipInterpolator(r.z, r.t).derivative()(r.z)
    u_from_t = 1.0 / dtdz
    u_rel = np.abs(u_from_t / r.u - 1.0)
    # 끝점은 PCHIP 한쪽 차분이라 정확도가 낮다 — 내부점만 판정용 요약에 쓴다
    u_rel_int = u_rel[1:-1]
    k_u = int(np.argmax(u_rel_int)) + 1
    gas = ct.Solution("gri30.yaml")
    ew, ea, excl = elem_check(zip(r.T, r.Y), gas, Y0)
    ymin = float(r.Y.min()); kmin = np.unravel_index(np.argmin(r.Y), r.Y.shape)

    print(f"  [고정 L 실행] status={r.status} ({r.message})")
    print(f"    벽시계 {r.wall_time_s:.2f} s | 내부 스텝 {r.n_steps} | nfev {r.nfev} "
          f"| njev {r.njev} | nlu {r.nlu}")
    print(f"    t(L) = {t_L:.12e} s  -> t(L)/τ_total − 1 = {t_L/TAU_TOTAL-1:.3e}")
    print(f"    T(L) = {r.T[-1]:.6f} K,  max T = {r.T.max():.6f} K @ z={r.z[np.argmax(r.T)]:.6e} m")
    print(f"    ρu 항등 검사  max|ρu/G − 1| = {gdev:.3e}  (정의상 항등 — 규율 ⑤)")
    print(f"    비자명: u=1/(dt/dz)[PCHIP] vs G/ρ  내부점 max 상대차 = "
          f"{u_rel_int.max():.3e} @ z={r.z[k_u]:.4e} m; 중앙값 {np.median(u_rel_int):.3e}")
    print(f"    ΣY 표류 max|ΣY−1| = {sumY.max():.3e}  (P3-G7 문턱 1e-8)")
    print(f"    원소 혼합 형태 여유비 max = {ew:.3e} (<1 이면 통과), max|ΔZ| = {ea:.3e}; "
          f"제외 원소 {excl}")
    print(f"    min Y = {ymin:.3e} ({r.species_names[kmin[1]]} @ z={r.z[kmin[0]]:.4e} m)")

    rows = [{"z_m": f"{r.z[k]:.12e}", "t_s": f"{r.t[k]:.12e}",
             "T_K": f"{r.T[k]:.9f}", "u_m_s": f"{r.u[k]:.9e}",
             "rho_kg_m3": f"{r.rho[k]:.9e}", "rhou_over_G_minus1": f"{r.G_check[k]/G-1:.3e}",
             "u_from_t_relerr": f"{u_rel[k]:.3e}", "sumY_minus1": f"{r.Y[k].sum()-1:.3e}",
             "dTdt_K_s": f"{r.dTdt[k]:.9e}",
             "Y_CH4": f"{r.y_of('CH4')[k]:.9e}", "Y_OH": f"{r.y_of('OH')[k]:.9e}",
             "Y_CO": f"{r.y_of('CO')[k]:.9e}"}
            for k in range(r.z.size)]
    io.write_table(io.TABLES / "phase3_pilot_z_trajectory.csv", rows,
                   meta(purpose="Phase 3 파일럿 z 도메인 궤적 (내부 스텝)",
                        L=f"{L:.10e} m"))
    summary = {
        "L_m": L, "t_L_s": float(t_L), "t_L_rel": float(t_L / TAU_TOTAL - 1),
        "T_L_K": float(r.T[-1]), "T_max_K": float(r.T.max()),
        "wall_event_s": r0.wall_time_s, "wall_s": r.wall_time_s,
        "n_steps": r.n_steps, "nfev": r.nfev, "njev": r.njev, "nlu": r.nlu,
        "rhou_dev_max": float(gdev), "u_from_t_relerr_max_interior": float(u_rel_int.max()),
        "u_from_t_relerr_median": float(np.median(u_rel_int)),
        "sumY_dev_max": float(sumY.max()), "elem_ratio_max": float(ew),
        "elem_absdev_max": float(ea), "Ymin": ymin,
        "Ymin_species": r.species_names[kmin[1]],
    }
    return r, summary


# ==========================================================================
# 파일럿 2 — 배치 기준해 (Cantera CVODES, 내부 스텝 기록)
# ==========================================================================
def pilot_batch():
    hr("파일럿 2 — 정압 배치 기준해 (IdealGasConstPressureReactor)")
    g = inlet()
    b = pfr.batch_trace(T_IN, P, np.array(g.Y), TAU_TOTAL, rtol=RTOL,
                        atol=settings.ADOPTED_ATOL,
                        max_steps=settings.ADOPTED_MAX_STEPS)
    dP = np.max(np.abs(b.P - P)) / P
    sumY = np.abs(b.Y.sum(axis=1) - 1.0)
    gas = ct.Solution("gri30.yaml")
    ew, ea, _ = elem_check(zip(b.T, b.Y), gas, np.array(g.Y))
    kpk = int(np.argmax(b.dTdt))
    print(f"  벽시계 {b.wall_time_s:.2f} s | 내부 스텝 {b.n_steps} | t_last={b.t[-1]:.6e} s")
    print(f"  T(t_last) = {b.T[-1]:.6f} K, max T = {b.T.max():.6f} K")
    print(f"  max dT/dt (내부 스텝 격자) = {b.dTdt[kpk]:.4e} K/s @ t = {b.t[kpk]:.6e} s "
          f"(정압 τ_ign 의 격자값 — P3-G4 정밀 추출은 승인 후)")
    print(f"  max|ΔP|/P = {dP:.2e}, max|ΣY−1| = {sumY.max():.2e}, 원소 여유비 {ew:.2e}")
    rows = [{"t_s": f"{b.t[k]:.12e}", "T_K": f"{b.T[k]:.9f}",
             "rho_kg_m3": f"{b.rho[k]:.9e}", "dTdt_K_s": f"{b.dTdt[k]:.9e}",
             "Y_CH4": f"{b.Y[k, b.species_names.index('CH4')]:.9e}",
             "Y_OH": f"{b.Y[k, b.species_names.index('OH')]:.9e}"}
            for k in range(b.t.size)]
    io.write_table(io.TABLES / "phase3_pilot_batch_trajectory.csv", rows,
                   meta(purpose="Phase 3 파일럿 배치 기준해 (내부 스텝)",
                        atol=settings.ADOPTED_ATOL))
    return b, {"wall_s": b.wall_time_s, "n_steps": b.n_steps,
               "T_end_K": float(b.T[-1]), "t_end_s": float(b.t[-1]),
               "dTdt_peak_grid_t_s": float(b.t[kpk]),
               "dP_rel_max": float(dP), "sumY_dev_max": float(sumY.max()),
               "elem_ratio_max": float(ew)}


# ==========================================================================
# 파일럿 3 — N-CSTR N ∈ {10, 100, 1000}
# ==========================================================================
def _run_chain(N: int):
    warnings.filterwarnings("ignore")
    return pfr.n_cstr_series(T_IN, P, PHI, TAU_TOTAL, N, ic="inlet",
                             eps=settings.ADOPTED_EPS, H=settings.ADOPTED_H)


def pilot_ncstr():
    hr(f"파일럿 3 — N단 CSTR 직렬 N ∈ {PILOT_N} (각 단 IC = 유입 상태)")
    t0 = time.perf_counter()
    with Pool(len(PILOT_N)) as pool:
        res = pool.map(_run_chain, PILOT_N)
    print(f"  (3개 체인 병렬, 총 벽시계 {time.perf_counter()-t0:.1f} s)")
    rows, summ = [], {}
    for r in res:
        tau_s = TAU_TOTAL / r.N
        iCH4 = r.species_names.index("CH4")
        for k in range(len(r.stage_status)):
            rows.append({"N": r.N, "stage": k, "t_out_s": f"{(k+1)*tau_s:.9e}",
                         "status": r.stage_status[k], "T_K": f"{r.stage_T[k]:.9f}",
                         "R_final": f"{r.stage_R[k]:.3e}",
                         "wall_s": f"{r.stage_wall[k]:.4f}",
                         "n_steps": int(r.stage_steps[k]),
                         "elem_ratio": f"{r.stage_elem_err[k]:.3e}",
                         "sumY_dev": f"{r.stage_sumY[k]:.3e}",
                         "Y_CH4": f"{r.stage_Y[k, iCH4]:.9e}"})
        sw = r.stage_wall
        labels = {s: r.stage_status.count(s) for s in set(r.stage_status)}
        print(f"  N={r.N:5d}: 체인 벽시계 {r.wall_time_s:7.1f} s | 단당 평균 "
              f"{sw.mean():.3f} s (최소 {sw.min():.3f}, 최대 {sw.max():.3f}) | "
              f"미수렴 {r.n_unconverged} | 끊김 {r.broken_at}")
        print(f"          라벨 {labels} | max R(H) {np.nanmax(r.stage_R):.2e}")
        print(f"          점화 단: ΔT 최대 단 = {r.ign_stage} (0-기반, t_out="
              f"{(r.ign_stage+1)*tau_s:.4e} s), T≥T_in+400 K 첫 단 = "
              f"{r.first_hot_stage} (t_out={(r.first_hot_stage+1)*tau_s:.4e} s)")
        print(f"          출구 T = {r.stage_T[-1]:.6f} K  [미리보기, 판정 아님]")
        summ[r.N] = {"wall_s": r.wall_time_s, "stage_mean_s": float(sw.mean()),
                     "stage_min_s": float(sw.min()), "stage_max_s": float(sw.max()),
                     "n_unconverged": r.n_unconverged, "broken_at": r.broken_at,
                     "labels": labels, "R_max": float(np.nanmax(r.stage_R)),
                     "ign_stage": r.ign_stage, "first_hot_stage": r.first_hot_stage,
                     "T_exit_K": float(r.stage_T[-1]),
                     "stage_T": r.stage_T.tolist()}
    io.write_table(io.TABLES / "phase3_pilot_ncstr_stages.csv", rows,
                   meta(purpose="Phase 3 파일럿 N-CSTR 단별 결과 (IC=유입 상태)",
                        eps=settings.ADOPTED_EPS, H=settings.ADOPTED_H))
    return res, summ


# ==========================================================================
# 시간 추정 (v17 §6)
# ==========================================================================
def time_estimate(zs, bs, ns):
    hr("소요시간 추정 (v17 §6)")
    # 단당 시간: N 에 따라 τ_s 가 다르므로 가장 가까운 파일럿 N 의 단당 평균을 쓴다
    pts = sorted(ns.items())
    Ns = np.array([k for k, _ in pts], float)
    per = np.array([v["stage_mean_s"] for _, v in pts])

    def per_stage(N):
        return float(np.interp(np.log10(N), np.log10(Ns), per))

    rows = []
    tot_serial = 0.0
    for N in FULL_N:
        est = N * per_stage(N)
        tot_serial += est
        rows.append({"item": f"N-CSTR N={N} (IC=유입)", "n_solves": N,
                     "per_solve_s": f"{per_stage(N):.3f}", "est_s": f"{est:.0f}"})
    extra = [
        ("N-CSTR N=1 (단일 CSTR, P3-D2)", 1, ns[min(ns)]["stage_mean_s"]),
        ("P3-D3 평형 IC 대조 N=100", 100, per_stage(100) * 1.5),
        ("z 도메인 재실행 (rtol 1e-10/1e-12, atol 수렴 연구 ~6회)", 8, zs["wall_s"] * 2.0),
        ("배치 재실행 (rtol 1e-10/1e-12)", 2, bs["wall_s"] * 2.0),
    ]
    for name, n, p in extra:
        tot_serial += n * p
        rows.append({"item": name, "n_solves": n, "per_solve_s": f"{p:.3f}",
                     "est_s": f"{n*p:.0f}"})
    longest = FULL_N[-1] * per_stage(FULL_N[-1])
    rows.append({"item": "합계 (직렬)", "n_solves": "", "per_solve_s": "",
                 "est_s": f"{tot_serial:.0f}"})
    rows.append({"item": "합계 (N별 체인 병렬 — 최장 체인 N=1600 이 지배)",
                 "n_solves": "", "per_solve_s": "", "est_s": f"{longest:.0f}"})
    for r in rows:
        print(f"  {r['item']:<58s} {r['est_s']:>7s} s")
    print(f"  N=1600 체인 단독 예상: {longest:.0f} s = {longest/60:.1f} 분")
    print(f"  전체 직렬 예상: {tot_serial:.0f} s = {tot_serial/60:.1f} 분 "
          f"({'30분 초과 → 병렬화 제안' if tot_serial > 1800 else '30분 이내'})")
    io.write_table(io.TABLES / "phase3_time_estimate.csv", rows,
                   meta(purpose="Phase 3 전체 소요시간 추정 (파일럿 기반)",
                        per_stage_basis=";".join(f"N{int(a)}:{b:.3f}s"
                                                 for a, b in zip(Ns, per))))
    return {"N1600_s": longest, "total_serial_s": tot_serial,
            "total_parallel_s": longest}


# ==========================================================================
# 그림
# ==========================================================================
def pilot_figure(zr, br, nres):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"   # 로그 눈금의 − 글리프
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    a = ax[0]
    a.plot(br.t * 1e3, br.T, "-", color="#444", lw=2.2, label="배치 (CVODES, 시간 도메인)")
    a.plot(zr.t * 1e3, zr.T, "--", color="#d62728", lw=1.2,
           label="PFR (a) z 도메인 (Radau), t(z) 공적분")
    a.set_xlabel("체류시간 t [ms]"); a.set_ylabel("T [K]")
    a.set_title("파일럿: 두 시간축 궤적 (판정 아님)")
    a.legend(fontsize=8); a.grid(alpha=0.3)
    a = ax[1]
    a.plot(zr.t * 1e3, zr.T, "-", color="#444", lw=1.5, label="PFR (a)")
    cols = {10: "#1f77b4", 100: "#2ca02c", 1000: "#ff7f0e"}
    rows = []
    for r in nres:
        tau_s = TAU_TOTAL / r.N
        t_out = (np.arange(len(r.stage_T)) + 1) * tau_s
        a.plot(t_out * 1e3, r.stage_T, "o-" if r.N <= 100 else "-",
               ms=3, lw=1, color=cols.get(r.N), label=f"N-CSTR N={r.N} (단 출구)")
        for k in range(len(r.stage_T)):
            rows.append({"series": f"NCSTR_N{r.N}", "t_s": f"{t_out[k]:.9e}",
                         "T_K": f"{r.stage_T[k]:.9f}"})
    for k in range(zr.t.size):
        rows.append({"series": "PFR_z", "t_s": f"{zr.t[k]:.12e}", "T_K": f"{zr.T[k]:.9f}"})
    for k in range(br.t.size):
        rows.append({"series": "batch", "t_s": f"{br.t[k]:.12e}", "T_K": f"{br.T[k]:.9f}"})
    a.set_xscale("log"); a.set_xlim(1e-2, 6.0)
    from matplotlib.ticker import FuncFormatter
    a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_xlabel("체류시간 t [ms] (로그)"); a.set_ylabel("T [K]")
    a.set_title("파일럿: N단 CSTR 단 출구 T (IC = 유입 상태)")
    a.legend(fontsize=8); a.grid(alpha=0.3, which="both")
    fig.suptitle(f"Phase 3 파일럿 — T_in={T_IN:.0f} K, 1 atm, φ={PHI}, "
                 f"τ_total={TAU_TOTAL:.1e} s, G={G} kg/(m²·s)", fontsize=10)
    fig.tight_layout()
    p = io.FIGURES / "phase3_pilot.png"
    fig.savefig(p, dpi=150); plt.close(fig)
    io.write_table(io.TABLES / "phase3_pilot_figure.csv", rows,
                   meta(purpose="phase3_pilot.png 대응 자료"))
    print(f"  그림: {p}")


def run_pilot():
    g = inlet()
    geq = make_gas(T_IN, P, PHI); geq.equilibrate("HP")
    hr("Phase 3 파일럿 (v17 §6) — 기준 상태")
    print(f"  Cantera {ct.__version__}, mech sha256 {io.provenance()['mech_sha256']}, "
          f"git {io.git_commit()}")
    print(f"  Y_CH4,0 = {g['CH4'].Y[0]:.9e},  HP 평형: T_eq = {geq.T:.4f} K, "
          f"Y_CH4,eq = {geq['CH4'].Y[0]:.3e}")
    zr, zs = pilot_z()
    br, bs = pilot_batch()
    nres, ns = pilot_ncstr()
    est = time_estimate(zs, bs, ns)
    pilot_figure(zr, br, nres)
    out = {"inlet": {"Y_CH4_0": float(g["CH4"].Y[0]), "T_eq_K": float(geq.T),
                     "Y_CH4_eq": float(geq["CH4"].Y[0])},
           "z": zs, "batch": bs, "ncstr": {str(k): v for k, v in ns.items()},
           "estimate": est}
    (io.TABLES / "phase3_pilot_summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n  요약 JSON: results/tables/phase3_pilot_summary.json")



# ==========================================================================
# 본계산 — N-CSTR 체인 (P3-G5, G6, D2, D3 의 원자료). v17 §7-4, 승인 A.
# ==========================================================================
CHAIN_JOBS = [(1, "inlet"), (100, "inlet"), (200, "inlet"), (400, "inlet"),
              (800, "inlet"), (1600, "inlet"), (100, "equilibrium")]


def _run_chain_job(job):
    warnings.filterwarnings("ignore")
    N, ic = job
    r = pfr.n_cstr_series(T_IN, P, PHI, TAU_TOTAL, N, ic=ic,
                          eps=settings.ADOPTED_EPS, H=settings.ADOPTED_H)
    tag = f"N{N}_{ic}"
    np.savez(io.CHECKPOINTS / f"phase3_chain_{tag}.npz",
             N=N, ic=ic, stage_T=r.stage_T, stage_Y=r.stage_Y,
             stage_R=r.stage_R, stage_wall=r.stage_wall,
             stage_steps=r.stage_steps, stage_elem_err=r.stage_elem_err,
             stage_sumY=r.stage_sumY,
             stage_status=np.array(r.stage_status, dtype=object),
             broken_at=r.broken_at, ign_stage=r.ign_stage,
             first_hot_stage=r.first_hot_stage, wall=r.wall_time_s,
             message=r.message, species=np.array(r.species_names, dtype=object))
    return tag, r.wall_time_s, r.n_unconverged, r.broken_at


def run_chains():
    hr(f"N-CSTR 체인 병렬 실행: {CHAIN_JOBS}")
    t0 = time.perf_counter()
    # 긴 작업부터 넣는다 (병렬 벽시계 = 최장 체인)
    jobs = sorted(CHAIN_JOBS, key=lambda j: -j[0])
    with Pool(len(jobs)) as pool:
        for tag, w, nu, br in pool.imap_unordered(_run_chain_job, jobs):
            print(f"  {tag}: 벽시계 {w:.1f} s, 미수렴 {nu}, 끊김 {br} "
                  f"(경과 {time.perf_counter()-t0:.0f} s)", flush=True)
    print(f"  총 벽시계 {time.perf_counter()-t0:.1f} s")


def figure_from_csv():
    """파일럿 그림만 CSV 에서 다시 그린다 (체인 재계산 없이)."""
    from types import SimpleNamespace as NS
    df = io.read_table(io.TABLES / "phase3_pilot_figure.csv")
    def ser(name):
        d = df[df.series == name]
        return d.t_s.to_numpy(float), d.T_K.to_numpy(float)
    zt, zT = ser("PFR_z"); bt, bT = ser("batch")
    nres = []
    for N in PILOT_N:
        _, T = ser(f"NCSTR_N{N}")
        nres.append(NS(N=N, stage_T=T))
    pilot_figure(NS(t=zt, T=zT), NS(t=bt, T=bT), nres)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    if cmd == "pilot":
        run_pilot()
    elif cmd == "chains":
        run_chains()
    elif cmd == "figure":
        figure_from_csv()
    else:
        raise SystemExit(f"unknown command {cmd!r}")

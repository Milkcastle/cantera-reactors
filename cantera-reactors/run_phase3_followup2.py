"""Phase 3 후속 2차 — 미해결 항목 (승인: "다 해보자").

    python run_phase3_followup2.py turning   # (2) 단일 CSTR 점화 접선분기점 τ_ign^turning(1600 K)
    python run_phase3_followup2.py decomp    # (4) τ = τ_ign 에서 10단이 최적인 이유 분해

N=6400 (1) 은 run_phase3_followup.py n6400 / g5, 누수 (3) 는 진단 스크립트 결과를
PHASE3_FOLLOWUP.md §8 에 기록한다.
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

from run_phase3 import P, PHI, T_IN, hr, meta
from run_phase3_followup import TAU_IGN_P, _pfr, _pfr_at_t
from src import cstr as C
from src import io_utils as io
from src import pfr
from src import settings
from src.mech import make_gas

warnings.filterwarnings("ignore")


# ==========================================================================
# (2) τ_ign^turning — 단일 CSTR, T_in = 1600 K, IC = 유입
# ==========================================================================
# 규율 ⑥ (실행 전 명시)
#  정의: 유입 IC 에서 출발한 CSTR 이 점화 분기(lit: T ≥ T_in + 100 K, R < ε)에
#        도달하는 **가장 짧은 τ**. 그 아래는 냉분기 (cold_steady) 다.
#        이것은 접선분기점 그 자체가 아니라 **유입 IC 의 흡인영역 경계**다 (v9 §3 과
#        같은 구분). 유입 상태가 냉분기 위에 있으면 두 값은 접선분기점에서 일치한다.
#  방법: log τ 이분법. 브래킷 [1e-7, 2.3366e-4] s (후자는 D2 에서 lit 실측).
#  (i) 실패 모드: 브래킷 안에서 indeterminate/marginal 이 나와 이진 판정이 안 됨
#      → 띠로 보고.
#  (iii) 구별력: 이진 판정이라 상대폭 1e-4 까지 좁힌다.
#  (iv) 전제: 지평 H 가 임계 감속보다 길 것. 위반 탐지 = H = 100 과 H = 1000 에서
#       최종 브래킷 비교 (상대차 보고).
#  (v) 유효숫자: H 의존성과 브래킷 폭 중 큰 것으로 정한다.
def _solve_inlet_ic(tau, H):
    g = make_gas(T_IN, P, PHI)
    Y = np.array(g.Y)
    return C.solve_cstr(T_IN, P, PHI, tau, init_TPY=(T_IN, P, Y),
                        eps=settings.ADOPTED_EPS, H=H)


def _bisect(H, lo, hi, rel=1e-4, log=None):
    n = 0
    while hi / lo - 1 > rel:
        mid = np.sqrt(lo * hi)
        s = _solve_inlet_ic(mid, H)
        n += 1
        if log is not None:
            log.append({"H": H, "tau_s": f"{mid:.8e}", "status": s.status,
                        "T_K": f"{s.T_ss:.4f}", "R": f"{s.R_final:.2e}",
                        "t_over_tau": f"{s.t_to_steady_over_tau:.1f}"})
        if s.status == C.STATUS_LIT:
            hi = mid
        elif s.status == C.STATUS_COLD:
            lo = mid
        else:
            return lo, hi, n, f"이분 중 {s.status} @ τ={mid:.6e} s ({s.message})"
    return lo, hi, n, ""


def run_turning():
    hr("(2) 단일 CSTR τ_ign^turning(1600 K), IC = 유입")
    log = []
    # 브래킷 확인
    for tau in (1e-7, TAU_IGN_P * 0.5):
        s = _solve_inlet_ic(tau, settings.ADOPTED_H)
        print(f"  브래킷 점검 τ={tau:.4e} s: {s.status}, T={s.T_ss:.3f} K, R={s.R_final:.1e}")
        log.append({"H": settings.ADOPTED_H, "tau_s": f"{tau:.8e}", "status": s.status,
                    "T_K": f"{s.T_ss:.4f}", "R": f"{s.R_final:.2e}",
                    "t_over_tau": f"{s.t_to_steady_over_tau:.1f}"})
    out = {}
    for H in (100.0, 1000.0):
        t0 = time.perf_counter()
        lo, hi, n, msg = _bisect(H, 1e-7, TAU_IGN_P * 0.5, log=log)
        out[H] = {"lo": lo, "hi": hi, "n": n, "msg": msg,
                  "wall": time.perf_counter() - t0}
        print(f"  H={H:.0f}: 브래킷 [{lo:.6e}, {hi:.6e}] s (상대폭 {hi/lo-1:.1e}), "
              f"{n}회, {out[H]['wall']:.0f} s {msg}")
    # 브래킷 양끝 상태
    for H in (100.0, 1000.0):
        for tau in (out[H]["lo"], out[H]["hi"]):
            s = _solve_inlet_ic(tau, H)
            print(f"   H={H:.0f} τ={tau:.6e} s → {s.status}, T={s.T_ss:.3f} K, "
                  f"R={s.R_final:.1e}, λ_slow={s.lambda_slow:.3e}")
    c100 = np.sqrt(out[100.0]["lo"] * out[100.0]["hi"])
    c1000 = np.sqrt(out[1000.0]["lo"] * out[1000.0]["hi"])
    dH = abs(c1000 / c100 - 1)
    print(f"  τ_ign^turning: H=100 → {c100:.5e} s, H=1000 → {c1000:.5e} s, "
          f"H 의존 상대차 {dH:.2e}")
    print(f"  τ_ign^turning / τ_ign,batch(정압) = {c1000/TAU_IGN_P:.4f}")
    io.write_table(io.TABLES / "phase3_fu2_turning.csv", log,
                   meta(purpose="후속2 (2) 단일 CSTR 점화 경계 이분법 기록 (IC=유입)",
                        eps=settings.ADOPTED_EPS))
    (io.TABLES / "phase3_fu2_turning.json").write_text(json.dumps(
        {"H100": out[100.0], "H1000": out[1000.0], "tau_turn_H100": c100,
         "tau_turn_H1000": c1000, "H_rel_diff": dH,
         "ratio_to_tau_ign_batch": c1000 / TAU_IGN_P}, indent=2, default=str),
        encoding="utf-8")


# ==========================================================================
# (4) τ = τ_ign 에서 10단이 최적인 이유 — 단별·종별 분해
# ==========================================================================
# 규율 ⑦: (a) 가설 "역혼합이 점화를 앞당기는 이득 vs 역혼합이 후기 연소를
#   늦추는 손실의 균형" 을 숫자로 분해. (b) N ∈ {1,2,5,10,20,50,100} 각 1회 + PFR.
#   (c) 가설이 숫자와 안 맞으면 그대로 보고하고 새 조사를 열지 않는다.
DEC_N = [1, 2, 5, 10, 20, 50, 100]
RADICALS = ["OH", "H", "O", "HO2", "CH2O", "H2O2", "CO"]


def _dec_job(N):
    warnings.filterwarnings("ignore")
    return N, pfr.n_cstr_series(T_IN, P, PHI, TAU_IGN_P, N, ic="inlet",
                                eps=settings.ADOPTED_EPS, H=settings.ADOPTED_H)


def run_decomp():
    hr("(4) τ = τ_ign 에서 N 별 분해")
    g0 = make_gas(T_IN, P, PHI); names = list(g0.species_names)
    iC = names.index("CH4"); Y0 = float(g0.Y[iC])
    geq = make_gas(T_IN, P, PHI); geq.equilibrate("HP")
    T_mid = 0.5 * (T_IN + geq.T)
    zr = _pfr(1e-12)
    with Pool(len(DEC_N)) as pool:
        res = dict(pool.map(_dec_job, DEC_N))
    rows = []; summ = {}
    # PFR 기준: T_mid 통과 시각
    from scipy.optimize import brentq
    k = int(np.argmax(zr.T >= T_mid))
    zs = brentq(lambda z: float(zr.sol.sol(z)[0]) - T_mid, zr.z[k - 1], zr.z[k])
    t_mid_pfr = float(zr.sol.sol(zs)[-1])
    print(f"  T_mid = (T_in + T_eq)/2 = {T_mid:.2f} K; PFR 통과 시각 {t_mid_pfr:.5e} s "
          f"(= {t_mid_pfr/TAU_IGN_P:.4f} τ)")
    for N in DEC_N:
        r = res[N]; ts = TAU_IGN_P / N
        tout = (np.arange(N) + 1) * ts
        hot = np.nonzero(r.stage_T >= T_mid)[0]
        k_ign = int(hot[0]) if hot.size else -1
        # 점화 단 '입구' 시각 = 그 단에 들어가기 전까지 쓴 체류시간
        t_before = k_ign * ts if k_ign >= 0 else float("nan")
        t_after = TAU_IGN_P - t_before if k_ign >= 0 else 0.0
        one_mx = float(r.stage_Y[-1, iC]) / Y0
        # 점화 직전 단 출구의 라디칼 vs 같은 시각 PFR
        rad = {}
        if k_ign >= 1:
            kk = k_ign - 1
            yp = _pfr_at_t(zr, tout[kk])
            for sp in RADICALS:
                j = names.index(sp)
                rad[sp] = float(r.stage_Y[kk, j] / yp[1 + j])
            T_pre, T_pre_pfr = float(r.stage_T[kk]), float(yp[0])
        else:
            T_pre = T_pre_pfr = float("nan")
        summ[N] = {"k_ign": k_ign, "t_before_ign_s": t_before,
                   "t_after_ign_s": t_after, "one_minus_X": one_mx,
                   "T_out_K": float(r.stage_T[-1]), "rad_ratio_pre": rad,
                   "T_pre": T_pre, "T_pre_pfr": T_pre_pfr,
                   "n_unconverged": r.n_unconverged,
                   "Y_CH4_ign_stage_out": float(r.stage_Y[k_ign, iC]) / Y0 if k_ign >= 0 else float("nan")}
        print(f"  N={N:3d}: 점화 단 {k_ign} (입구 시각 {t_before/TAU_IGN_P if k_ign>=0 else float('nan'):.3f} τ), "
              f"점화 후 남은 체류 {t_after/TAU_IGN_P:.3f} τ, 점화 단 출구 Y_CH4/Y0 "
              f"{summ[N]['Y_CH4_ign_stage_out']:.2e}, 출구 1−X {one_mx:.2e}, T_out {r.stage_T[-1]:.1f} K, "
              f"미수렴 {r.n_unconverged}")
        if rad:
            print(f"         점화 직전 단 출구 / 같은 시각 PFR: T {T_pre:.1f} vs {T_pre_pfr:.1f} K; "
                  + ", ".join(f"{sp} ×{v:.3g}" for sp, v in rad.items()))
        for kk in range(N):
            rows.append({"N": N, "stage": kk, "t_out_s": f"{tout[kk]:.6e}",
                         "T_K": f"{r.stage_T[kk]:.4f}",
                         "Y_CH4_over_Y0": f"{r.stage_Y[kk, iC]/Y0:.4e}",
                         **{f"Y_{sp}": f"{r.stage_Y[kk, names.index(sp)]:.4e}" for sp in RADICALS}})
    for kk, t in enumerate(zr.t):
        if kk % 10 == 0 or kk == zr.t.size - 1:
            if t > TAU_IGN_P * 1.001:
                break
            rows.append({"N": "PFR", "stage": kk, "t_out_s": f"{t:.6e}", "T_K": f"{zr.T[kk]:.4f}",
                         "Y_CH4_over_Y0": f"{zr.Y[kk, iC]/Y0:.4e}",
                         **{f"Y_{sp}": f"{zr.Y[kk, names.index(sp)]:.4e}" for sp in RADICALS}})
    yL = _pfr_at_t(zr, TAU_IGN_P)
    summ["PFR"] = {"t_mid_s": t_mid_pfr, "one_minus_X": float(yL[1 + iC]) / Y0,
                   "T_out_K": float(yL[0])}
    print(f"  PFR: T_mid 통과 {t_mid_pfr/TAU_IGN_P:.4f} τ, 출구 1−X {summ['PFR']['one_minus_X']:.3e}, "
          f"T_out {yL[0]:.1f} K")
    io.write_table(io.TABLES / "phase3_fu2_decomp.csv", rows,
                   meta(purpose="후속2 (4) τ=τ_ign 단별 T·CH4·라디칼 (그림 phase3_fu2_decomp.png)",
                        tau_s=f"{TAU_IGN_P:.8e}", T_mid_K=f"{T_mid:.3f}"))
    (io.TABLES / "phase3_fu2_decomp.json").write_text(
        json.dumps({str(k): v for k, v in summ.items()}, indent=2, ensure_ascii=False,
                   default=str), encoding="utf-8")
    _fig_decomp(res, zr, Y0, iC, T_mid)


def _fig_decomp(res, zr, Y0, iC, T_mid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    m = zr.t <= TAU_IGN_P * 1.0001
    ax[0].plot(zr.t[m] / TAU_IGN_P, zr.T[m], "k-", lw=1.5, label="PFR")
    ax[1].semilogy(zr.t[m] / TAU_IGN_P, np.maximum(zr.Y[m, iC] / Y0, 1e-16), "k-", lw=1.5,
                   label="PFR")
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(DEC_N)))
    for N, c in zip(DEC_N, cols):
        r = res[N]
        t = np.concatenate(([0.0], (np.arange(N) + 1) / N))
        T = np.concatenate(([T_IN], r.stage_T))
        Yc = np.concatenate(([1.0], r.stage_Y[:, iC] / Y0))
        ax[0].step(t, T, where="post", color=c, lw=1, label=f"N={N}")
        ax[1].step(t, np.maximum(Yc, 1e-16), where="post", color=c, lw=1, label=f"N={N}")
    ax[0].axhline(T_mid, color="gray", ls=":", lw=0.8)
    ax[0].set_xlabel("t / τ_ign"); ax[0].set_ylabel("T [K] (단 출구, 계단)")
    ax[1].set_xlabel("t / τ_ign"); ax[1].set_ylabel("Y_CH4 / Y_CH4,in")
    ax[0].set_title("τ = τ_ign: 단 출구 온도"); ax[1].set_title("τ = τ_ign: 미연 연료 분율")
    from matplotlib.ticker import FuncFormatter
    ax[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0e}"))
    for a in ax:
        a.legend(fontsize=7); a.grid(alpha=0.3)
    fig.suptitle(f"Phase 3 후속2 (4) — τ = τ_ign = {TAU_IGN_P:.4e} s, T_in = 1600 K", fontsize=10)
    fig.tight_layout()
    fig.savefig(io.FIGURES / "phase3_fu2_decomp.png", dpi=150); plt.close(fig)
    print("  그림 results/figures/phase3_fu2_decomp.png ↔ tables/phase3_fu2_decomp.csv")


if __name__ == "__main__":
    {"turning": run_turning, "decomp": run_decomp}[sys.argv[1]]()

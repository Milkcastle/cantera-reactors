"""Phase 3 후속 4건 (승인: v17 최종 보고 후 "전부").

    python run_phase3_followup.py n3200   # ② G5 점근 확인용 N=3200 체인 (백그라운드, ~1 h)
    python run_phase3_followup.py g5      # ② N=100..3200 출구 T 비 + 제2 관측량 (점화 위치)
    python run_phase3_followup.py ext     # ③ 소염 규칙 수정의 Phase 2 영향 + D3 재실행
    python run_phase3_followup.py g2      # ① G2 보간 없는 재측정
    python run_phase3_followup.py d2      # ④ D2 τ ≈ τ_ign 근처 스윕

결과는 results/tables/phase3_fu_*.csv/json, 보고는 results/PHASE3_FOLLOWUP.md.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cantera as ct
import numpy as np

from run_phase3 import (G, L_FILE, P, PHI, T_IN, TAU_TOTAL, hr, inlet, meta)
from src import cstr as C
from src import io_utils as io
from src import pfr
from src import settings
from src.mech import make_gas

warnings.filterwarnings("ignore")


def save_chain(r, tag):
    np.savez(io.CHECKPOINTS / f"phase3_chain_{tag}.npz",
             N=r.N, ic=r.ic, stage_T=r.stage_T, stage_Y=r.stage_Y,
             stage_R=r.stage_R, stage_wall=r.stage_wall,
             stage_steps=r.stage_steps, stage_elem_err=r.stage_elem_err,
             stage_sumY=r.stage_sumY,
             stage_status=np.array(r.stage_status, dtype=object),
             broken_at=r.broken_at, ign_stage=r.ign_stage,
             first_hot_stage=r.first_hot_stage, wall=r.wall_time_s,
             message=r.message, species=np.array(r.species_names, dtype=object))


def run_n3200(N=3200):
    hr(f"② N={N} 체인 (IC = 유입, 본계산과 같은 설정)")
    r = pfr.n_cstr_series(T_IN, P, PHI, TAU_TOTAL, N, ic="inlet",
                          eps=settings.ADOPTED_EPS, H=settings.ADOPTED_H,
                          progress=True)
    save_chain(r, f"N{N}_inlet")
    print(f"  벽시계 {r.wall_time_s:.1f} s, 미수렴 {r.n_unconverged}, 끊김 {r.broken_at}, "
          f"T_exit {r.stage_T[-1]:.9f} K")


TAU_IGN_P = 4.67311391e-04      # s, P3-G4 정밀값 (정압, argmax dT/dt)


def _atol_chosen():
    s = json.loads((io.TABLES / "phase3_a9_summary.json").read_text(encoding="utf-8"))
    return s["atol"]["chosen_T"], s["atol"]["chosen_Y"]


def _pfr(rtol=1e-12, z_end=None):
    aT, aY = _atol_chosen()
    g = inlet()
    L = json.loads(L_FILE.read_text())["L_m"] if z_end is None else z_end
    return pfr.integrate_pfr_z(T_IN, P, np.array(g.Y), G, L, rtol=rtol,
                               atol_T=aT, atol_Y=aY, dense=True)


def _pfr_at_t(zr, tstar):
    """조밀출력에서 t(z) = t* 를 풀어 그 점의 상태 (보간 경로 없음 — 적분기 자체 다항식)."""
    from scipy.optimize import brentq
    k = int(np.searchsorted(zr.t, tstar))
    zs = brentq(lambda z: float(zr.sol.sol(z)[-1]) - tstar, zr.z[k - 1], zr.z[k],
                xtol=1e-300, rtol=4 * np.finfo(float).eps, maxiter=500)
    return zr.sol.sol(zs)


# ==========================================================================
# ② G5 점근 확인 — N=3200 추가 + 제2 관측량
# ==========================================================================
# 규율 ⑥ (실행 전 명시)
#  G5 원판정 (4구간) 은 바꾸지 않는다. 1600→3200 은 점근 진단 (diagnostic).
#  제2 관측량: **고정 체류시간 t* 에서의 T**. t* = m·τ_total/100 은 N = 100·2^k
#    체인 모두에서 정확히 단 출구 시각이라 체인 쪽 보간이 없다. PFR 쪽은 조밀출력.
#    t* ∈ {0.40, 0.60, 1.00} ms 를 결과를 보기 전에 고정한다 (점화 전 / 점화 직후 / 이완).
#  (i) 실패 모드: 비가 0.5 로 가지 않음.  (ii) 독립성: N 입력, 기준은 방법 (a).
#  (iii) 1차 0.5 / 2차 0.25 / 비수렴 1.0.  (iv) 전 단 수렴 — 미수렴 수 보고.
#  (v) e 가 PFR 기준 불확실성(rtol 1e-10 vs 1e-12 차)의 10배 이상일 것.
T_STARS = [4.0e-4, 6.0e-4, 1.0e-3]


def run_g5():
    hr("② G5 점근 확인 (N=100..3200) + 고정 t* 에서의 T")
    NS = [100, 200, 400, 800, 1600, 3200, 6400]
    ch = {}
    for N in NS:
        p_ = io.CHECKPOINTS / f"phase3_chain_N{N}_inlet.npz"
        if p_.exists():
            ch[N] = dict(np.load(p_, allow_pickle=True))
    NS = [N for N in NS if N in ch]
    z12 = _pfr(1e-12); z10 = _pfr(1e-10)
    Tref = float(z12.T[-1]); dref = abs(float(z10.T[-1]) - Tref)
    rows = []; out = {"N": NS}
    obs = {"T_exit": {N: float(ch[N]["stage_T"][-1]) - Tref for N in NS}}
    refu = {"T_exit": dref}
    for ts in T_STARS:
        Tp = float(_pfr_at_t(z12, ts)[0]); Tp10 = float(_pfr_at_t(z10, ts)[0])
        key = f"T_at_{ts*1e3:.2f}ms"
        obs[key] = {}
        refu[key] = abs(Tp - Tp10)
        for N in NS:
            k = int(round(ts * N / TAU_TOTAL)) - 1
            assert abs((k + 1) * TAU_TOTAL / N - ts) < 1e-15
            obs[key][N] = float(ch[N]["stage_T"][k]) - Tp
        print(f"  PFR T({ts*1e3:.2f} ms) = {Tp:.6f} K (rtol 1e-10 과 차 {refu[key]:.1e} K)")
    for key, e in obs.items():
        print(f"\n  [{key}]  (기준 불확실성 {refu[key]:.1e} K)")
        for N in NS:
            print(f"    N={N:5d}: e = {e[N]:+.5e} K")
        for a, b in zip(NS[:-1], NS[1:]):
            r = e[b] / e[a]
            tag = "원판정 구간" if (key == "T_exit" and b <= 1600) else "진단"
            print(f"    e({b})/e({a}) = {r:+.4f}  p = {-np.log2(abs(r)):.3f}  "
                  f"{'∈' if 0.40 <= r <= 0.60 else '∉'} [0.40,0.60]  ({tag})")
            rows.append({"observable": key, "N": a, "2N": b, "e_N_K": f"{e[a]:.6e}",
                         "e_2N_K": f"{e[b]:.6e}", "ratio": f"{r:.5f}",
                         "order_p": f"{-np.log2(abs(r)):.4f}",
                         "in_window": bool(0.40 <= r <= 0.60), "role": tag,
                         "ref_uncert_K": f"{refu[key]:.2e}"})
    for N in NS:
        st = list(ch[N]["stage_status"])
        nunc = sum(1 for s in st if s not in pfr.CONVERGED_STATUSES)
        print(f"  (iv) N={N}: 미수렴 {nunc}/{len(st)}, R_max {float(np.nanmax(ch[N]['stage_R'])):.1e}, "
              f"벽시계 {float(ch[N]['wall']):.0f} s")
        out.setdefault("unconverged", {})[N] = nunc
    io.write_table(io.TABLES / "phase3_fu_G5.csv", rows,
                   meta(purpose="후속② G5 점근 확인 (그림 phase3_fu_G5.png)",
                        T_ref_K=f"{Tref:.9f}", t_stars_s=";".join(f"{t:.2e}" for t in T_STARS)))
    out["obs"] = {k: {str(n): v for n, v in d.items()} for k, d in obs.items()}
    out["ref_uncert"] = refu
    (io.TABLES / "phase3_fu_G5.json").write_text(json.dumps(out, indent=2, ensure_ascii=False,
                                                            default=str), encoding="utf-8")
    _fig_g5(obs, NS)


def _fig_g5(obs, NS):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    cols = ["k", "#1f77b4", "#2ca02c", "#d62728"]
    for (key, e), c in zip(obs.items(), cols):
        ax[0].loglog(NS, [abs(e[N]) for N in NS], "o-", color=c, ms=4, label=key)
        rs = [e[b] / e[a] for a, b in zip(NS[:-1], NS[1:])]
        ax[1].semilogx(NS[1:], rs, "o-", color=c, ms=4, label=key)
    e0 = obs["T_exit"]
    ax[0].loglog(NS, [abs(e0[NS[-1]]) * NS[-1] / N for N in NS], ":", color="gray",
                 label="기울기 −1")
    ax[0].set_xlabel("N"); ax[0].set_ylabel("|e(N)| [K]"); ax[0].legend(fontsize=7)
    ax[0].set_title("|T_N − T_PFR| (출구 및 고정 t*)"); ax[0].grid(alpha=0.3, which="both")
    ax[1].axhspan(0.40, 0.60, color="#2ca02c", alpha=0.15, label="[0.40, 0.60]")
    ax[1].axhline(0.5, color="gray", lw=0.6, ls=":")
    ax[1].set_ylim(-0.2, 1.3)
    ax[1].text(400, -0.15, "T(1.00 ms): e(400)/e(200) = −7.53 (축 밖, 부호 전환)",
               fontsize=7, color="#d62728", ha="center")
    ax[1].set_xlabel("2N"); ax[1].set_ylabel("e(2N)/e(N)"); ax[1].legend(fontsize=7)
    ax[1].set_title("오차비 (1차 → 0.5)"); ax[1].grid(alpha=0.3)
    for a in ax:
        a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a.xaxis.set_minor_formatter(NullFormatter())
        a.set_xticks(NS if a is ax[0] else NS[1:])
    ax[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0e}"))
    fig.suptitle("Phase 3 후속② — N단 CSTR 수렴 차수, N = 100…3200", fontsize=10)
    fig.tight_layout()
    fig.savefig(io.FIGURES / "phase3_fu_G5.png", dpi=150); plt.close(fig)
    print(f"  그림 results/figures/phase3_fu_G5.png ↔ tables/phase3_fu_G5.csv")


# ==========================================================================
# ③ 소염 규칙 — Phase 2 영향 전수 확인 + D3 재실행
# ==========================================================================
def _old_cstr():
    """수정 전 src/cstr.py (백업) 를 별도 모듈로 적재."""
    import importlib.util
    bk = Path(__file__).resolve().parent / "results" / "checkpoints" / "cstr_before_ext.py.txt"
    from importlib.machinery import SourceFileLoader
    spec = importlib.util.spec_from_file_location(
        "src._cstr_old", bk, loader=SourceFileLoader("src._cstr_old", str(bk)))
    m = importlib.util.module_from_spec(spec)
    sys.modules["src._cstr_old"] = m          # dataclass 가 모듈을 찾을 수 있게
    spec.loader.exec_module(m)
    return m


def run_ext():
    hr("③ 소염 규칙 수정 (ΔT_pot > 2·EXT_DT 일 때만 붕괴 조기 종료)")
    # (1) Phase 2 의 모든 유입 조건에서 ΔT_pot — 규칙이 바뀌는지 전수 판정
    inlets = sorted({(300.0, p) for p in (0.5, 0.7, 1.0, 1.3)} | {(1000.0, 1.0)}
                    | {(T_IN, PHI)})
    rows = []
    for Ti, ph_ in inlets:
        g = make_gas(Ti, P, ph_); g.equilibrate("HP")
        dTp = g.T - Ti
        rows.append({"T_in_K": Ti, "phi": ph_, "T_ad_K": f"{g.T:.3f}",
                     "dT_pot_K": f"{dTp:.3f}",
                     "rule_active": bool(dTp > C.EXT_POT_FACTOR * C.EXT_DT)})
        print(f"  유입 T_in={Ti:.0f} K, φ={ph_}: ΔT_pot = {dTp:.1f} K → 규칙 "
              f"{'적용 (변화 없음)' if rows[-1]['rule_active'] else '**비활성 (변화)**'}")
    io.write_table(io.TABLES / "phase3_fu_ext_phase2_inlets.csv", rows,
                   meta(purpose="후속③ Phase 2 유입 조건별 소염 규칙 적용 여부",
                        EXT_DT=C.EXT_DT, EXT_POT_FACTOR=C.EXT_POT_FACTOR))
    # (2) 실측 before/after — Phase 2 파일럿 5케이스 (IC 그대로) 를 구·신 코드로
    old = _old_cstr()
    cases = [(300.0, 1.0, "hot"), (300.0, 1e-3, "hot"), (300.0, 1e-5, "hot"),
             (1000.0, 1e-6, "cold"), (1000.0, 10.0, "hot")]
    cmp_rows = []
    for Ti, tau, ic in cases:
        init = None if ic == "hot" else (Ti, P, np.array(make_gas(Ti, P, PHI).Y))
        a = old.solve_cstr(Ti, P, PHI, tau, init_TPY=init, eps=settings.ADOPTED_EPS,
                           H=settings.ADOPTED_H)
        b = C.solve_cstr(Ti, P, PHI, tau, init_TPY=init, eps=settings.ADOPTED_EPS,
                         H=settings.ADOPTED_H)
        same = (a.status == b.status and a.T_ss == b.T_ss and a.n_steps == b.n_steps)
        print(f"  Phase 2 파일럿 T_in={Ti:.0f} K τ={tau:.0e} s IC={ic}: 구 {a.status} "
              f"{a.T_ss:.6f} K / 신 {b.status} {b.T_ss:.6f} K → "
              f"{'동일 (비트 단위)' if same else '**다름**'}")
        cmp_rows.append({"T_in_K": Ti, "tau_s": f"{tau:.1e}", "IC": ic,
                         "status_before": a.status, "status_after": b.status,
                         "T_before_K": f"{a.T_ss:.9f}", "T_after_K": f"{b.T_ss:.9f}",
                         "n_steps_before": a.n_steps, "n_steps_after": b.n_steps,
                         "identical": same})
    # (3) Phase 3 D3 의 1단 (실측 오작동 지점) 구·신
    de = dict(np.load(io.CHECKPOINTS / "phase3_chain_N100_equilibrium.npz", allow_pickle=True))
    T_up = float(de["stage_T"][0]); Y_up = np.array(de["stage_Y"][0])
    a = old.solve_cstr(T_up, P, PHI, TAU_TOTAL / 100, init_TPY=None, eps=settings.ADOPTED_EPS,
                       H=settings.ADOPTED_H, inlet_TPY=(T_up, P, Y_up))
    b = C.solve_cstr(T_up, P, PHI, TAU_TOTAL / 100, init_TPY=None, eps=settings.ADOPTED_EPS,
                     H=settings.ADOPTED_H, inlet_TPY=(T_up, P, Y_up))
    print(f"  D3 1단 (유입 {T_up:.3f} K, ΔT_pot {b.dT_pot:.1f} K): 구 {a.status} {a.T_ss:.3f} K "
          f"R={a.R_final:.1e} / 신 {b.status} {b.T_ss:.3f} K R={b.R_final:.1e}")
    cmp_rows.append({"T_in_K": f"{T_up:.3f}", "tau_s": f"{TAU_TOTAL/100:.1e}",
                     "IC": "equilibrium (Phase3 D3 stage1)",
                     "status_before": a.status, "status_after": b.status,
                     "T_before_K": f"{a.T_ss:.9f}", "T_after_K": f"{b.T_ss:.9f}",
                     "n_steps_before": a.n_steps, "n_steps_after": b.n_steps,
                     "identical": a.status == b.status and a.T_ss == b.T_ss})
    io.write_table(io.TABLES / "phase3_fu_ext_before_after.csv", cmp_rows,
                   meta(purpose="후속③ 소염 규칙 수정 전/후 분류 비교"))
    # (4) D3 재실행 — N=100 평형 IC 체인 (신 규칙), 유입 IC 체인과 비교
    hr("③ D3 재실행: N=100, 각 단 IC = 평형")
    r = pfr.n_cstr_series(T_IN, P, PHI, TAU_TOTAL, 100, ic="equilibrium",
                          eps=settings.ADOPTED_EPS, H=settings.ADOPTED_H)
    save_chain(r, "N100_equilibrium_v2")
    di = dict(np.load(io.CHECKPOINTS / "phase3_chain_N100_inlet.npz", allow_pickle=True))
    dT = r.stage_T - di["stage_T"][:len(r.stage_T)]
    labels = {s: r.stage_status.count(s) for s in set(r.stage_status)}
    print(f"  평형 IC: 완료 {len(r.stage_status)}/100, 끊김 {r.broken_at}, 라벨 {labels}, "
          f"R_max {np.nanmax(r.stage_R):.1e}, 벽시계 {r.wall_time_s:.0f} s")
    print(f"  출구 T: 평형 IC {r.stage_T[-1]:.6f} K vs 유입 IC {di['stage_T'][-1]:.6f} K "
          f"(차 {r.stage_T[-1]-di['stage_T'][-1]:+.3e} K)")
    kmax = int(np.argmax(np.abs(dT)))
    print(f"  단별 |ΔT| 최대 {abs(dT[kmax]):.1f} K @ 단 {kmax}; |ΔT| > 1 K 인 단 수 "
          f"{int(np.sum(np.abs(dT) > 1.0))}; 마지막으로 |ΔT|>1 K 인 단 "
          f"{int(np.nonzero(np.abs(dT) > 1.0)[0][-1]) if np.any(np.abs(dT) > 1.0) else -1}")
    io.write_table(io.TABLES / "phase3_fu_D3.csv",
                   [{"stage": k, "t_out_s": f"{(k+1)*TAU_TOTAL/100:.4e}",
                     "T_eqIC_K": f"{r.stage_T[k]:.6f}", "status_eqIC": r.stage_status[k],
                     "R_eqIC": f"{r.stage_R[k]:.2e}",
                     "T_inletIC_K": f"{di['stage_T'][k]:.6f}",
                     "dT_K": f"{dT[k]:.6e}"} for k in range(len(r.stage_T))],
                   meta(purpose="후속③ D3 재실행: 평형 IC vs 유입 IC, N=100"))
    (io.TABLES / "phase3_fu_ext.json").write_text(json.dumps({
        "inlets": rows, "before_after": cmp_rows,
        "D3": {"broken_at": r.broken_at, "labels": labels,
               "T_exit_eq": float(r.stage_T[-1]), "T_exit_inlet": float(di["stage_T"][-1]),
               "max_dT": float(abs(dT[kmax])), "max_dT_stage": kmax,
               "n_stage_dT_gt_1K": int(np.sum(np.abs(dT) > 1.0)),
               "R_max": float(np.nanmax(r.stage_R)), "wall_s": r.wall_time_s}},
        indent=2, ensure_ascii=False, default=str), encoding="utf-8")


# ==========================================================================
# ① G2 — 보간 경로 없는 재측정
# ==========================================================================
# 규율 ⑥ (실행 전 명시)
#  (i) 실패 모드: rtol 을 100배 조여도 c 매칭 오차가 5배 이상 줄지 않음.
#  (ii) 독립성: 상태는 각 적분기의 **자기 다항식**에서만 얻는다 — PFR 은 Radau
#       조밀출력, 배치는 CVODES 의 advance(t*) (내부 Nordsieck 보간). PCHIP 없음.
#       c* 에 해당하는 z*, t* 는 그 자기 다항식 위에서 brentq 로 푼다.
#  (iii) 정식화 버그 → 불변, 이산화 오차 → 감소.
#  (iv) 전제: 역산 오차 |c(x*) − c*| 가 판정값에 기여하지 않을 것 → 보고.
#       또 하나: 오차가 **배정밀도 바닥**(T ~1e-15·T, Y ~ 1e-16/Y) 에 닿지 않을 것.
#  (v) 문턱 5배는 원 게이트 그대로.
def _batch_state_at(tstar, rtol):
    g = inlet()
    r = ct.IdealGasConstPressureReactor(g, energy="on", clone=True)
    net = ct.ReactorNet([r]); net.rtol = rtol; net.atol = settings.ADOPTED_ATOL
    net.max_steps = settings.ADOPTED_MAX_STEPS
    net.advance(tstar)
    return float(r.phase.T), np.array(r.phase.Y)


def run_g2():
    from scipy.optimize import brentq
    hr("① G2 재측정 — 보간 경로 없음 (자기 다항식 + 근찾기)")
    C_GRID = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5,
              0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
    g0 = make_gas(T_IN, P, PHI); i = g0.species_names.index("CH4")
    Y0 = float(g0.Y[i]); g0.equilibrate("HP"); Yeq = float(g0.Y[i])
    cf = lambda y: (Y0 - y) / (Y0 - Yeq)
    res = {}; rows = []
    for rt in (1e-10, 1e-12):
        t0 = time.perf_counter()
        zr = _pfr(rt)
        br = pfr.batch_trace(T_IN, P, np.array(inlet().Y), 1.2e-3, rtol=rt,
                             atol=settings.ADOPTED_ATOL)
        cb = cf(br.Y[:, i]); cz = cf(zr.Y[:, i])
        mT = mY = 0.0; inv = 0.0; nev = 0
        for cc in C_GRID:
            kz = int(np.argmax(cz >= cc))
            zs = brentq(lambda z: cf(zr.sol.sol(z)[1 + i]) - cc, zr.z[kz - 1], zr.z[kz],
                        xtol=1e-300, rtol=4 * np.finfo(float).eps, maxiter=500)
            yz = zr.sol.sol(zs); Tp, Yp = float(yz[0]), yz[1:-1]
            kb = int(np.argmax(cb >= cc))
            cnt = [0]

            def fb(t):
                cnt[0] += 1
                return cf(_batch_state_at(t, rt)[1][i]) - cc
            ts = brentq(fb, br.t[kb - 1], br.t[kb], xtol=1e-300,
                        rtol=4 * np.finfo(float).eps, maxiter=200)
            nev += cnt[0]
            Tb, Yb = _batch_state_at(ts, rt)
            inv = max(inv, abs(cf(Yp[i]) - cc), abs(cf(Yb[i]) - cc))
            eT = abs(Tp - Tb) / Tb
            m = (Yb > 1e-6) | (Yp > 1e-6)
            e = np.abs(Yp[m] - Yb[m]) / Yb[m]
            j = int(np.argmax(e))
            mT = max(mT, eT); mY = max(mY, float(e[j]))
            rows.append({"rtol": f"{rt:.0e}", "c": cc, "z_star_m": f"{zs:.12e}",
                         "t_star_s": f"{ts:.12e}", "T_relerr": f"{eT:.4e}",
                         "Y_relerr_max": f"{e[j]:.4e}",
                         "Y_worst": g0.species_names[np.nonzero(m)[0][j]]})
        res[rt] = {"T": mT, "Y": mY, "inv": inv, "batch_evals": nev,
                   "wall": time.perf_counter() - t0}
        print(f"  rtol {rt:.0e}: max T {mT:.3e}, max Y {mY:.3e}; 역산 |c(x*)−c*| ≤ {inv:.1e}; "
              f"배치 재적분 {nev}회, {res[rt]['wall']:.0f} s")
    rT = res[1e-10]["T"] / res[1e-12]["T"]; rY = res[1e-10]["Y"] / res[1e-12]["Y"]
    print(f"  G2 감소비: T {rT:.2f}, Y {rY:.2f} → {'PASS' if min(rT, rY) >= 5 else 'FAIL'} (≥5)")
    print(f"  G1 (보간 없음, rtol 1e-10): T {res[1e-10]['T']:.3e} < 1e-5, "
          f"Y {res[1e-10]['Y']:.3e} < 1e-4")
    io.write_table(io.TABLES / "phase3_fu_G2.csv", rows,
                   meta(purpose="후속① G2 보간 없는 c 매칭 (자기 다항식 + brentq)"))
    (io.TABLES / "phase3_fu_G2.json").write_text(json.dumps(
        {"res": {f"{k:.0e}": v for k, v in res.items()}, "ratio_T": rT, "ratio_Y": rY},
        indent=2), encoding="utf-8")


# ==========================================================================
# ④ D2 — τ ≈ τ_ign 근처 전환율
# ==========================================================================
# 규율 ⑦: (a) 체류시간 분포가 전환율을 가르는 τ 영역에서 PFR / 단일 / N단 비교.
#  (b) τ = {0.5, 1, 2}·τ_ign,P, N = {1, 10, 100} + PFR, 각 1회. (c) 새 조사 없음.
D2_FACT = [0.5, 1.0, 2.0]
D2_N = [1, 10, 100]


def _d2_job(job):
    warnings.filterwarnings("ignore")
    f, N = job
    tau = f * TAU_IGN_P
    r = pfr.n_cstr_series(T_IN, P, PHI, tau, N, ic="inlet",
                          eps=settings.ADOPTED_EPS, H=settings.ADOPTED_H)
    return f, N, tau, r.stage_T[-1], r.stage_Y[-1], r.n_unconverged, r.broken_at, \
        r.wall_time_s, r.message, r.ign_stage


def run_d2():
    from multiprocessing import Pool
    hr("④ D2: τ ≈ τ_ign 근처 CH4 전환율")
    g0 = make_gas(T_IN, P, PHI); i = g0.species_names.index("CH4")
    Y0 = float(g0.Y[i])
    zr = _pfr(1e-12)
    jobs = [(f, N) for N in sorted(D2_N, reverse=True) for f in D2_FACT]
    with Pool(len(jobs)) as pool:
        out = pool.map(_d2_job, jobs)
    rows = []
    for f in D2_FACT:
        tau = f * TAU_IGN_P
        y = _pfr_at_t(zr, tau)
        rows.append({"tau_over_tau_ign": f, "tau_s": f"{tau:.4e}", "reactor": "PFR",
                     "N": "inf", "X_CH4": f"{1 - y[1 + i] / Y0:.6e}",
                     "one_minus_X": f"{y[1 + i] / Y0:.4e}", "T_out_K": f"{y[0]:.3f}",
                     "n_unconverged": 0, "note": ""})
        for (ff, N, tau_, T, Y, nu, br_, w, msg, ig) in sorted(out, key=lambda o: o[1]):
            if ff != f:
                continue
            rows.append({"tau_over_tau_ign": f, "tau_s": f"{tau_:.4e}",
                         "reactor": "단일 CSTR" if N == 1 else f"{N}단 CSTR", "N": N,
                         "X_CH4": f"{1 - Y[i] / Y0:.6e}", "one_minus_X": f"{Y[i] / Y0:.4e}",
                         "T_out_K": f"{T:.3f}", "n_unconverged": nu,
                         "note": (f"끊김 {br_}: {msg}" if br_ >= 0 else "")
                         + f" 점화단 {ig}, {w:.0f} s"})
    for r in rows:
        print(f"  τ={r['tau_over_tau_ign']}·τ_ign ({r['tau_s']} s) {r['reactor']:<10s} "
              f"X = {r['X_CH4']}  T_out = {r['T_out_K']} K  미수렴 {r['n_unconverged']} {r['note']}")
    io.write_table(io.TABLES / "phase3_fu_D2.csv", rows,
                   meta(purpose="후속④ D2 τ≈τ_ign 근처 CH4 전환율",
                        tau_ign_P_s=f"{TAU_IGN_P:.8e}", Y_CH4_in=f"{Y0:.9e}"))


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"n3200": run_n3200, "n6400": lambda: run_n3200(6400), "g5": run_g5, "ext": run_ext, "g2": run_g2,
     "d2": run_d2}[cmd]()

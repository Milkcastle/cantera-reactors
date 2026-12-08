"""Phase 3 N-CSTR 분석 — P3-G5, G6, G7/G8 (N-CSTR 쪽), D2, D3.

체인은 다시 돌리지 않는다. results/checkpoints/phase3_chain_*.npz 를 읽는다.
기준 해는 방법 (a) z 도메인 해 (v2 §7.2, A10).

실행:  python run_phase3_chains.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cantera as ct
import numpy as np

from run_phase3 import (G, L_FILE, P, PHI, T_IN, TAU_TOTAL, elem_check, hr,
                        inlet, meta)
from src import cstr as C
from src import io_utils as io
from src import pfr
from src import settings
from src.mech import make_gas

warnings.filterwarnings("ignore")
NS = [100, 200, 400, 800, 1600]


def load(tag):
    d = np.load(io.CHECKPOINTS / f"phase3_chain_{tag}.npz", allow_pickle=True)
    return {k: d[k] for k in d.files}


def pfr_ref(rtol):
    s = json.loads((io.TABLES / "phase3_a9_summary.json").read_text(encoding="utf-8"))
    aT, aY = s["atol"]["chosen_T"], s["atol"]["chosen_Y"]
    g = inlet()
    L = json.loads(L_FILE.read_text())["L_m"]
    zr = pfr.integrate_pfr_z(T_IN, P, np.array(g.Y), G, L, rtol=rtol,
                             atol_T=aT, atol_Y=aY, dense=False)
    return zr, aT, aY


def fnum(v, f=".9e"):
    return format(v, f) if isinstance(v, float) else v


def main():
    out = {}
    g0 = make_gas(T_IN, P, PHI); Y0v = np.array(g0.Y)
    names = list(g0.species_names); iCH4 = names.index("CH4")
    geq = make_gas(T_IN, P, PHI); geq.equilibrate("HP")
    Y0, Yeq = float(Y0v[iCH4]), float(geq.Y[iCH4])

    hr("기준해: z 도메인 PFR 출구 (rtol 1e-10, 1e-12)")
    z10, aT, aY = pfr_ref(1e-10)
    z12, _, _ = pfr_ref(1e-12)
    Tref = float(z12.T[-1])
    prec = abs(float(z10.T[-1]) - Tref)
    print(f"  T(L): rtol 1e-10 {z10.T[-1]:.9f} K, rtol 1e-12 {Tref:.9f} K (차 {prec:.2e} K)")

    hr("P3-G5 (A10) 수렴 차수, P3-G6")
    ch = {N: load(f"N{N}_inlet") for N in NS}
    rows, e = [], {}
    for N in NS:
        d = ch[N]; st = list(d["stage_status"])
        nunc = sum(1 for s in st if s not in pfr.CONVERGED_STATUSES)
        e[N] = float(d["stage_T"][-1]) - Tref
        ig = int(d["ign_stage"])
        rows.append({"N": N, "T_exit_K": f"{float(d['stage_T'][-1]):.9f}",
                     "e_K": f"{e[N]:.6e}", "e_rel": f"{e[N]/Tref:.3e}",
                     "n_stages_done": len(st), "n_unconverged": nunc,
                     "broken_at": int(d["broken_at"]),
                     "R_max": f"{float(np.nanmax(d['stage_R'])):.2e}",
                     "ign_stage": ig, "t_out_ign_stage_s": f"{(ig+1)*TAU_TOTAL/N:.4e}",
                     "chain_wall_s": f"{float(d['wall']):.1f}"})
        print(f"  N={N:5d}: T_exit {float(d['stage_T'][-1]):.6f} K, e = {e[N]:+.4e} K "
              f"(상대 {e[N]/Tref:+.2e}), 미수렴 {nunc}/{len(st)}, R_max "
              f"{float(np.nanmax(d['stage_R'])):.1e}, 점화 단 {ig} (t_out {(ig+1)*TAU_TOTAL/N:.4e} s)")
    ratios = []
    for a, b in zip(NS[:-1], NS[1:]):
        r = e[b] / e[a]
        ok = bool(0.40 <= r <= 0.60)
        ratios.append({"N": a, "2N": b, "ratio": r, "pass": ok,
                       "order_p": float(-np.log2(abs(r)))})
        print(f"  e({b})/e({a}) = {r:.4f} (국소 차수 p = {-np.log2(abs(r)):.3f}) → "
              f"{'PASS' if ok else 'FAIL'} (구간 [0.40, 0.60])")
    g5 = all(r["pass"] for r in ratios)
    Rmax = max(float(np.nanmax(ch[N]["stage_R"])) for N in NS)
    print(f"  (v) e(800) 의 10% = {abs(e[800])*0.1:.2e} K; 기준해 rtol 변화 {prec:.2e} K; "
          f"전 단 R_max {Rmax:.1e}")
    g6 = abs(e[1600] / Tref)
    print(f"  P3-G6: N=1600 |e|/T_ref = {g6:.3e} (< 5e-3 → {'PASS' if g6 < 5e-3 else 'FAIL'})")
    io.write_table(io.TABLES / "phase3_G5_convergence.csv", rows,
                   meta(purpose="P3-G5/G6 N-CSTR 출구 T 오차 (그림 phase3_G5.png)",
                        T_ref_K=f"{Tref:.9f}", ref="z 도메인 rtol 1e-12",
                        atol_T_used=aT, atol_Y_used=aY, eps=settings.ADOPTED_EPS))
    out["G5"] = {"e": e, "ratios": ratios, "pass": g5, "T_ref": Tref,
                 "ref_rtol_diff_K": prec, "R_max": Rmax}
    out["G6"] = {"rel": g6, "pass": bool(g6 < 5e-3)}

    hr("P3-G7 (N-CSTR): 단 내부 + 체인 출구 대 신선 유입")
    gas = ct.Solution("gri30.yaml"); g7 = {}
    for N in NS:
        d = ch[N]
        ewc, eac, _ = elem_check(zip(d["stage_T"], d["stage_Y"]), gas, Y0v)
        g7[N] = {"stage_elem": float(np.nanmax(d["stage_elem_err"])),
                 "stage_sumY": float(np.nanmax(d["stage_sumY"])),
                 "chain_elem": float(ewc), "chain_elem_abs": float(eac),
                 "chain_sumY": float(np.max(np.abs(d["stage_Y"].sum(axis=1) - 1)))}
        v = g7[N]
        print(f"  N={N:5d}: 단 내부 원소 여유비 {v['stage_elem']:.2e}, |ΣY−1| {v['stage_sumY']:.1e}; "
              f"체인 대 신선 유입 여유비 {v['chain_elem']:.2e} (|ΔZ| {v['chain_elem_abs']:.1e}), "
              f"|ΣY−1| {v['chain_sumY']:.1e}")
    out["G7_ncstr"] = g7

    hr("P3-G8 (N-CSTR): 단 출구 c 단조성")
    g8 = {}
    for N in NS:
        c = np.concatenate(([0.0], (Y0 - ch[N]["stage_Y"][:, iCH4]) / (Y0 - Yeq)))
        dc = np.diff(c); neg = np.nonzero(dc < 0)[0]
        g8[N] = {"n_decrease": int(neg.size), "min_dc": float(dc.min()),
                 "c_exit": float(c[-1])}
        print(f"  N={N:5d}: 감소 {neg.size} 곳 (min Δc {dc.min():.2e}), c_exit {c[-1]:.12f}")
    out["G8_ncstr"] = g8

    hr("P3-D2: τ = 5.0e-03 s 에서 CH4 전환율 X = 1 − Y_CH4,out / Y_CH4,in")
    d2 = []
    df = io.read_table(io.TABLES / "phase3_pilot_ncstr_stages.csv")
    for N in [1, 10, 100, 200, 400, 800, 1000, 1600]:
        if N in (10, 1000):
            dd = df[df.N == N].sort_values("stage")
            Yo, To, src_ = float(dd.Y_CH4.iloc[-1]), float(dd.T_K.iloc[-1]), "파일럿"
        else:
            d = load(f"N{N}_inlet")
            Yo, To, src_ = float(d["stage_Y"][-1, iCH4]), float(d["stage_T"][-1]), "본계산"
        d2.append({"reactor": "단일 CSTR" if N == 1 else f"{N}단 CSTR", "N": N,
                   "X_CH4": 1 - Yo / Y0, "one_minus_X": Yo / Y0,
                   "Y_CH4_out": Yo, "T_out_K": To, "source": src_})
    Yp = float(z12.Y[-1, iCH4])
    d2.append({"reactor": "PFR (z 도메인)", "N": "inf", "X_CH4": 1 - Yp / Y0,
               "one_minus_X": Yp / Y0, "Y_CH4_out": Yp, "T_out_K": Tref,
               "source": "rtol 1e-12"})
    d2.append({"reactor": "HP 평형", "N": "-", "X_CH4": 1 - Yeq / Y0,
               "one_minus_X": Yeq / Y0, "Y_CH4_out": Yeq, "T_out_K": float(geq.T),
               "source": "equilibrate HP"})
    for r in d2:
        print(f"  {r['reactor']:<16s} 1−X = {r['one_minus_X']:.3e}, Y_CH4 = {r['Y_CH4_out']:.3e}, "
              f"T_out = {r['T_out_K']:.3f} K ({r['source']})")
    io.write_table(io.TABLES / "phase3_D2_conversion.csv",
                   [{k: fnum(v) for k, v in r.items()} for r in d2],
                   meta(purpose="P3-D2 같은 τ 에서 CH4 전환율 (그림 phase3_G5.png 우측)",
                        Y_CH4_in=f"{Y0:.9e}", Y_CH4_eq=f"{Yeq:.3e}"))
    out["D2"] = d2

    hr("P3-D3: N=100, 각 단 IC = 평형 vs 유입")
    de = load("N100_equilibrium"); di = ch[100]
    st = list(de["stage_status"])
    print(f"  평형 IC 체인: 완료 단 {len(st)}, 끊김 {int(de['broken_at'])}, 상태 {st}")
    print(f"  메시지: {str(de['message'])}")
    for k in range(len(st)):
        print(f"   단 {k}: 평형 IC T={float(de['stage_T'][k]):.6f} K, R={float(de['stage_R'][k]):.2e}"
              f" | 유입 IC T={float(di['stage_T'][k]):.6f} K, R={float(di['stage_R'][k]):.2e}")
    k = int(de["broken_at"])
    d3b = {}
    if k >= 0:
        T_up = float(de["stage_T"][k - 1]) if k > 0 else T_IN
        Y_up = np.array(de["stage_Y"][k - 1]) if k > 0 else Y0v
        s = C.solve_cstr(T_up, P, PHI, TAU_TOTAL / 100, init_TPY=None,
                         eps=settings.ADOPTED_EPS, H=settings.ADOPTED_H,
                         inlet_TPY=(T_up, P, Y_up))
        s2 = C.solve_cstr(T_up, P, PHI, TAU_TOTAL / 100, init_TPY=(T_up, P, Y_up),
                          eps=settings.ADOPTED_EPS, H=settings.ADOPTED_H,
                          inlet_TPY=(T_up, P, Y_up))
        print(f"  [재현] 단 {k} 유입 T={T_up:.3f} K, IC=평형: status={s.status}, T={s.T_ss:.3f} K, "
              f"R={s.R_final:.2e}, ever_hot={s.ever_hot}, 적분 t/τ={s.t_to_steady_over_tau:.3f}")
        print(f"         message: {s.message}")
        print(f"  [대조] 같은 유입, IC=유입: status={s2.status}, T={s2.T_ss:.3f} K, R={s2.R_final:.2e}")
        d3b = {"stage": k, "T_up": T_up, "status": s.status, "T_ss": s.T_ss,
               "R_final": s.R_final, "ever_hot": s.ever_hot,
               "t_over_tau": s.t_to_steady_over_tau, "message": s.message,
               "inlet_ic_status": s2.status, "inlet_ic_T": s2.T_ss,
               "inlet_ic_R": s2.R_final}
    out["D3"] = {"stages_done": len(st), "broken_at": k, "status": st,
                 "T_eqIC": [float(x) for x in de["stage_T"]],
                 "T_inletIC": [float(x) for x in di["stage_T"][:len(st)]],
                 "broken": d3b}
    (io.TABLES / "phase3_chains_summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print("  -> results/tables/phase3_chains_summary.json")


if __name__ == "__main__":
    main()

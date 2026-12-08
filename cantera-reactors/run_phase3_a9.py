"""Phase 3 A9 — z 도메인 (a) vs 배치: P3-G1, G2, G3, G4, G7, G8, D1 + atol 수렴 연구.

실행:  python run_phase3_a9.py

규율 ⑥ (i)~(v) 는 results/PHASE3_PILOT_REPORT.md §6 에 실행 전 명시했다
(G1 은 v17 §4 예시 채택).
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cantera as ct
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator as PI
from scipy.optimize import brentq, minimize_scalar

from run_phase3 import (ATOL_T0, ATOL_Y0, ATOL_t0, G, L_FILE, P, PHI, RTOL,
                        T_IN, TAU_TOTAL, elem_check, hr, inlet, meta)
from src import io_utils as io
from src import pfr
from src import settings
from src.mech import make_gas

warnings.filterwarnings("ignore")

C_GRID = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5,
          0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
Y_FLOOR = 1e-6          # P3-G1: Y_i > 1e-6 인 종만 판정
G1_T_TOL, G1_Y_TOL = 1e-5, 1e-4


def _L():
    return json.loads(L_FILE.read_text())["L_m"]


def _ceq():
    g = make_gas(T_IN, P, PHI)
    Y0 = float(g["CH4"].Y[0])
    g.equilibrate("HP")
    return Y0, float(g["CH4"].Y[0])


def _cvar(Y_ch4, Y0, Yeq):
    return (Y0 - np.asarray(Y_ch4)) / (Y0 - Yeq)


def batch_on_times(times, rtol, atol=settings.ADOPTED_ATOL):
    """배치를 주어진 시각들에서 기록 (net.advance — CVODES 자체 보간).
    출력점 밀도 2배 검사(⑥-(iv))용."""
    g = inlet()
    r = ct.IdealGasConstPressureReactor(g, energy="on", clone=True)
    net = ct.ReactorNet([r]); net.rtol = rtol; net.atol = atol
    net.max_steps = settings.ADOPTED_MAX_STEPS
    T, Y = [], []
    for tt in times:
        if tt > 0:
            net.advance(tt)
        ph = r.phase
        T.append(ph.T); Y.append(np.array(ph.Y))
    return np.array(T), np.array(Y)


class Traj:
    """한 해의 표본 (자기 독립변수 x 위의 T, Y) — PCHIP 보간 + c 역산."""

    def __init__(self, x, T, Y, iCH4, Y0, Yeq):
        self.x = np.asarray(x); self.T = np.asarray(T); self.Y = np.asarray(Y)
        self.c = _cvar(self.Y[:, iCH4], Y0, Yeq)
        self.fc = PI(self.x, self.c); self.fT = PI(self.x, self.T)
        self.fY = PI(self.x, self.Y, axis=0)

    def at_c(self, cc):
        k = int(np.argmax(self.c >= cc))
        if k == 0 or self.c[k] < cc:
            raise ValueError(f"c={cc} 에 도달하지 않음 (max c={self.c.max():.6f})")
        xs = brentq(lambda x: float(self.fc(x)) - cc, self.x[k - 1], self.x[k],
                    xtol=1e-300, rtol=4 * np.finfo(float).eps, maxiter=500)
        return xs, float(self.fT(xs)), np.asarray(self.fY(xs))


def g1_metrics(tp, tb, names):
    rows = []; mT = mY = 0.0
    for cc in C_GRID:
        _, Tp, Yp = tp.at_c(cc)
        _, Tb, Yb = tb.at_c(cc)
        eT = abs(Tp - Tb) / Tb
        m = (Yb > Y_FLOOR) | (Yp > Y_FLOOR)
        e = np.abs(Yp[m] - Yb[m]) / Yb[m]
        j = int(np.argmax(e)); kk = np.nonzero(m)[0][j]
        rows.append({"c": cc, "T_pfr_K": Tp, "T_batch_K": Tb, "T_relerr": eT,
                     "Y_relerr_max": float(e[j]), "Y_worst": names[kk],
                     "n_species_judged": int(m.sum())})
        mT = max(mT, eT); mY = max(mY, float(e[j]))
    return mT, mY, rows


def solve_z(rtol, aT, aY):
    g = inlet()
    return pfr.integrate_pfr_z(T_IN, P, np.array(g.Y), G, _L(), rtol=rtol,
                               atol_T=aT, atol_Y=aY, atol_t=ATOL_t0, dense=True)


def solve_b(rtol):
    g = inlet()
    return pfr.batch_trace(T_IN, P, np.array(g.Y), TAU_TOTAL, rtol=rtol,
                           atol=settings.ADOPTED_ATOL,
                           max_steps=settings.ADOPTED_MAX_STEPS)


def trajs(zr, br, dense2=False):
    Y0, Yeq = _ceq()
    names = zr.species_names; i = names.index("CH4"); ns = len(names)
    if not dense2:
        return (Traj(zr.z, zr.T, zr.Y, i, Y0, Yeq),
                Traj(br.t, br.T, br.Y, i, Y0, Yeq))
    z2 = np.sort(np.concatenate((zr.z, 0.5 * (zr.z[1:] + zr.z[:-1]))))
    S = zr.sol.sol(z2)
    t2 = np.sort(np.concatenate((br.t, 0.5 * (br.t[1:] + br.t[:-1]))))
    T2, Y2 = batch_on_times(t2, br.rtol)
    return (Traj(z2, S[0], S[1:1 + ns].T, i, Y0, Yeq),
            Traj(t2, T2, Y2, i, Y0, Yeq))


def _vertex(x3, y3):
    """3점 포물선 꼭짓점. **중심화·척도화한 좌표에서** 푼다.

    1차 실행에서 원좌표 np.polyfit 을 썼더니 x ~ 4.67e-4 s, 간격 ~1e-10 s 에서
    조건수가 붕괴해 배치 꼭짓점이 브래킷 밖(4.6657e-4 s)으로 튀었다
    (조밀 스캔의 실제 최댓값은 4.67311e-4 s). 도구 결함이었다 (규율 ⑤).
    """
    x3 = np.asarray(x3, float); y3 = np.asarray(y3, float)
    x0 = x3[1]; h = max(x3[2] - x3[1], x3[1] - x3[0])
    a = np.polyfit((x3 - x0) / h, y3, 2)
    return float(x0 + h * (-a[1] / (2 * a[0])))


def tau_ign_pfr(zr):
    """argmax 해석적 dT/dt — 내부 스텝 격자값, 포물선, 조밀출력 정밀화."""
    rhs = pfr._ZRHS(ct.Solution("gri30.yaml"), P, G)
    ns = len(zr.species_names)
    k = int(np.argmax(zr.dTdt))

    def f(z):
        y = zr.sol.sol(z)
        return -rhs.dTdt(y[0], y[1:1 + ns])
    res = minimize_scalar(f, bounds=(zr.z[k - 1], zr.z[k + 1]), method="bounded",
                          options={"xatol": 1e-15 * zr.z[-1], "maxiter": 500})
    return {"grid": float(zr.t[k]), "parabola": _vertex(zr.t[k - 1:k + 2], zr.dTdt[k - 1:k + 2]),
            "refined": float(zr.sol.sol(res.x)[-1]), "dTdt_max": float(-res.fun)}


def tau_ign_batch(br):
    k = int(np.argmax(br.dTdt))
    g = inlet()
    r = ct.IdealGasConstPressureReactor(g, energy="on", clone=True)
    net = ct.ReactorNet([r]); net.rtol = br.rtol; net.atol = br.atol
    net.max_steps = settings.ADOPTED_MAX_STEPS
    tt = np.linspace(br.t[k - 1], br.t[k + 1], 2001); dd = []
    for x in tt:
        net.advance(x); ph = r.phase
        dd.append(float(-np.dot(ph.partial_molar_enthalpies, ph.net_production_rates)
                        / (ph.density * ph.cp_mass)))
    dd = np.array(dd); j = int(np.clip(np.argmax(dd), 1, len(dd) - 2))
    return {"grid": float(br.t[k]), "parabola": _vertex(br.t[k - 1:k + 2], br.dTdt[k - 1:k + 2]),
            "refined": _vertex(tt[j - 1:j + 2], dd[j - 1:j + 2]), "dTdt_max": float(dd[j])}


def elem_sumY(T, Y):
    g = inlet(); gas = ct.Solution("gri30.yaml")
    ew, ea, excl = elem_check(zip(T, Y), gas, np.array(g.Y))
    return float(ew), float(ea), float(np.max(np.abs(Y.sum(axis=1) - 1))), excl


def monotone_c(c, x):
    d = np.diff(c); neg = np.nonzero(d < 0)[0]
    return {"n_decrease": int(neg.size), "min_dc": float(d.min()),
            "worst_x": float(x[neg[np.argmin(d[neg])]]) if neg.size else float("nan"),
            "max_c": float(np.max(c)),
            "intervals": [(float(x[k]), float(x[k + 1]), float(d[k])) for k in neg[:20]]}


def main():
    out = {}
    hr("atol 수렴 연구 (z 도메인; ⑥-(v): G1 판정값에서 유도)")
    br10 = solve_b(1e-10)
    atol_rows = []
    for aY in (1e-15, 1e-18, 1e-21):
        for aT in (1e-4, 1e-6, 1e-8):
            zr = solve_z(1e-10, aT, aY)
            mT, mY, _ = g1_metrics(*trajs(zr, br10), zr.species_names)
            atol_rows.append({"atol_T_K": aT, "atol_Y": aY, "G1_T_max": mT,
                              "G1_Y_max": mY, "T_L_K": float(zr.T[-1]),
                              "n_steps": zr.n_steps, "nfev": zr.nfev,
                              "wall_s": zr.wall_time_s, "status": zr.status})
            print(f"  atol_T={aT:.0e} K atol_Y={aY:.0e}: G1 T {mT:.3e}, Y {mY:.3e}, "
                  f"T(L)={zr.T[-1]:.6f} K, 스텝 {zr.n_steps}, {zr.wall_time_s:.1f} s",
                  flush=True)
    ref = atol_rows[-1]
    stable = [r for r in atol_rows
              if abs(r["G1_T_max"] / ref["G1_T_max"] - 1) < 0.10
              and abs(r["G1_Y_max"] / ref["G1_Y_max"] - 1) < 0.10]
    chosen = max(stable, key=lambda r: (r["atol_Y"], r["atol_T_K"]))
    for r in atol_rows:
        r["stable_within_10pct"] = any(r is s for s in stable)
        r["chosen"] = r is chosen
    aT, aY = chosen["atol_T_K"], chosen["atol_Y"]
    print(f"  기준(가장 조임 1e-8/1e-21) G1: T {ref['G1_T_max']:.3e}, Y {ref['G1_Y_max']:.3e}")
    print(f"  10% 이내 {len(stable)}/9 → 채택(가장 느슨): atol_T={aT:.0e} K, atol_Y={aY:.0e}")
    io.write_table(io.TABLES / "phase3_atol_study.csv",
                   [{k: (f"{v:.6e}" if isinstance(v, float) else v) for k, v in r.items()}
                    for r in atol_rows],
                   meta(purpose="z 도메인 atol 배열 수렴 연구 (G1 판정값 기준)"))
    out["atol"] = {"rows": atol_rows, "chosen_T": aT, "chosen_Y": aY,
                   "n_stable": len(stable)}

    res = {}
    for rt in (1e-10, 1e-12):
        hr(f"rtol = {rt:.0e} (양쪽), atol_T={aT:.0e} K, atol_Y={aY:.0e}")
        zr = solve_z(rt, aT, aY); br = solve_b(rt)
        mT, mY, rows = g1_metrics(*trajs(zr, br), zr.species_names)
        mT2, mY2, _ = g1_metrics(*trajs(zr, br, dense2=True), zr.species_names)
        ivT = abs(mT2 / mT - 1); ivY = abs(mY2 / mY - 1)
        print(f"  [G1] max T 상대 {mT:.3e} (문턱 1e-5), max Y 상대 {mY:.3e} (문턱 1e-4)")
        print(f"  [G1-(iv)] 밀도 2배: T {mT2:.3e} (변화 {ivT*100:.2f}%), "
              f"Y {mY2:.3e} (변화 {ivY*100:.2f}%)")
        for r in rows:
            print(f"     c={r['c']:<5} T_err {r['T_relerr']:.2e}  Y_err {r['Y_relerr_max']:.2e}"
                  f" ({r['Y_worst']}, {r['n_species_judged']}종)")
        # D1 naive 시간축
        fT = PI(br.t, br.T); fY = PI(br.t, br.Y, axis=0)
        tk = zr.t[1:]; Tb = fT(tk); Yb = fY(tk)
        eT = np.abs(zr.T[1:] - Tb) / Tb
        m = Yb > Y_FLOOR
        eY = np.where(m, np.abs(zr.Y[1:] - Yb) / np.where(m, Yb, 1.0), 0.0)
        kT = int(np.argmax(eT)); kY = np.unravel_index(np.argmax(eY), eY.shape)
        d1 = {"T_max": float(eT[kT]), "T_at_t": float(tk[kT]), "T_at_T": float(zr.T[1:][kT]),
              "Y_max": float(eY[kY]), "Y_at_t": float(tk[kY[0]]),
              "Y_species": zr.species_names[kY[1]], "Y_at_T": float(zr.T[1:][kY[0]])}
        print(f"  [D1] naive: T 최대 {d1['T_max']:.3e} @ t={d1['T_at_t']:.4e} s "
              f"(T={d1['T_at_T']:.0f} K); Y 최대 {d1['Y_max']:.3e} ({d1['Y_species']}) "
              f"@ t={d1['Y_at_t']:.4e} s")
        # G3
        zb = pfr.axial_map_from_batch(br.t, br.rho, G)
        msk = zr.z > 0
        ez = np.abs(PI(br.t, zb)(zr.t[msk]) - zr.z[msk]) / zr.z[msk]
        zb_tr = cumulative_trapezoid(G / br.rho, br.t, initial=0.0)
        ez_tr = np.abs(PI(br.t, zb_tr)(zr.t[msk]) - zr.z[msk]) / zr.z[msk]
        kz = int(np.argmax(ez))
        g3 = {"max": float(ez.max()), "at_z": float(zr.z[msk][kz]),
              "max_trapz": float(ez_tr.max()), "median": float(np.median(ez))}
        print(f"  [G3] z(t) 상대 최대 {g3['max']:.3e} @ z={g3['at_z']:.4e} m, 중앙값 "
              f"{g3['median']:.2e} (사다리꼴이면 최대 {g3['max_trapz']:.3e})")
        # G4
        ip = tau_ign_pfr(zr); ib = tau_ign_batch(br)
        e4 = abs(ip["refined"] / ib["refined"] - 1)
        e4p = abs(ip["parabola"] / ib["parabola"] - 1)
        print(f"  [G4] τ_ign PFR {ip['refined']:.9e} s (격자 {ip['grid']:.6e}, 포물선 "
              f"{ip['parabola']:.9e}); 배치 {ib['refined']:.9e} s (격자 {ib['grid']:.6e}, "
              f"포물선 {ib['parabola']:.9e}); 상대오차 정밀 {e4:.3e}, 포물선끼리 {e4p:.3e}")
        # G7
        ewp, eap, syp, excl = elem_sumY(zr.T, zr.Y)
        ewb, eab, syb, _ = elem_sumY(br.T, br.Y)
        print(f"  [G7] PFR 원소 여유비 {ewp:.2e} (|ΔZ| {eap:.1e}), |ΣY−1| {syp:.2e}; "
              f"배치 {ewb:.2e} (|ΔZ| {eab:.1e}), {syb:.2e}; 제외 {excl}")
        # G8
        Y0, Yeq = _ceq(); i = zr.species_names.index("CH4")
        mp = monotone_c(_cvar(zr.Y[:, i], Y0, Yeq), zr.t)
        mb = monotone_c(_cvar(br.Y[:, i], Y0, Yeq), br.t)
        print(f"  [G8] c 감소 구간 수: PFR {mp['n_decrease']} (min Δc {mp['min_dc']:.2e}), "
              f"배치 {mb['n_decrease']} (min Δc {mb['min_dc']:.2e}); max c PFR "
              f"{mp['max_c']:.15f}")
        res[rt] = {"G1": {"T": mT, "Y": mY, "rows": rows, "T2": mT2, "Y2": mY2,
                          "ivT": ivT, "ivY": ivY},
                   "D1": d1, "G3": g3,
                   "G4": {"pfr": ip, "batch": ib, "relerr": e4, "relerr_parabola": e4p},
                   "G7": {"pfr_elem": ewp, "pfr_elem_abs": eap, "pfr_sumY": syp,
                          "batch_elem": ewb, "batch_elem_abs": eab, "batch_sumY": syb},
                   "G8": {"pfr": mp, "batch": mb},
                   "T_L_K": float(zr.T[-1]), "z_wall": zr.wall_time_s,
                   "b_wall": br.wall_time_s, "z_steps": zr.n_steps, "b_steps": br.n_steps}
        if rt == 1e-10:
            io.write_table(io.TABLES / "phase3_D1_naive.csv",
                           [{"t_s": f"{tk[k]:.12e}", "T_K": f"{zr.T[k+1]:.6f}",
                             "T_relerr": f"{eT[k]:.4e}",
                             "Ymax_relerr": f"{eY[k].max():.4e}"} for k in range(tk.size)],
                           meta(purpose="P3-D1 naive 시간축 점별 오차 (그림 phase3_A9.png)",
                                rtol=rt, atol_T=aT, atol_Y=aY))
    r10, r12 = res[1e-10], res[1e-12]
    out["G2"] = {"ratio_T": r10["G1"]["T"] / r12["G1"]["T"],
                 "ratio_Y": r10["G1"]["Y"] / r12["G1"]["Y"]}
    out["res"] = {f"{k:.0e}": v for k, v in res.items()}
    hr("A9 요약")
    print(f"  P3-G1: T {r10['G1']['T']:.3e} (<1e-5: {r10['G1']['T'] < G1_T_TOL}), "
          f"Y {r10['G1']['Y']:.3e} (<1e-4: {r10['G1']['Y'] < G1_Y_TOL}); (iv) 변화 "
          f"T {r10['G1']['ivT']*100:.1f}%, Y {r10['G1']['ivY']*100:.1f}%")
    print(f"  P3-G2: 감소비 T {out['G2']['ratio_T']:.2f}, Y {out['G2']['ratio_Y']:.2f} (≥5)")
    print(f"  P3-G3: {r10['G3']['max']:.3e} (<1e-4: {r10['G3']['max'] < 1e-4})")
    print(f"  P3-G4: {r10['G4']['relerr']:.3e} (<1e-4: {r10['G4']['relerr'] < 1e-4})")
    trow = []
    for rt, rr in res.items():
        for r in rr["G1"]["rows"]:
            trow.append({"rtol": f"{rt:.0e}",
                         **{k: (f"{v:.9e}" if isinstance(v, float) else v)
                            for k, v in r.items()}})
    io.write_table(io.TABLES / "phase3_G1_cmatch.csv", trow,
                   meta(purpose="P3-G1/G2 진행변수 c 매칭 오차 (그림 phase3_A9.png)",
                        atol_T=aT, atol_Y=aY))
    (io.TABLES / "phase3_a9_summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print("  -> results/tables/phase3_a9_summary.json")


if __name__ == "__main__":
    main()

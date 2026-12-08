"""Phase 3 그림 — 각 그림에 대응 CSV (§5 함정 11).

    results/figures/phase3_A9.png  ↔ tables/phase3_G1_cmatch.csv, phase3_D1_naive.csv
    results/figures/phase3_G5.png  ↔ tables/phase3_G5_figure.csv

실행:  python run_phase3_figs.py   (계산 결과 파일만 읽는다)
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from run_phase3 import TAU_TOTAL, meta
from src import io_utils as io

warnings.filterwarnings("ignore")
plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
FMT = FuncFormatter(lambda v, _: f"{v:g}")


def sci(ax, axis="y"):
    f = FuncFormatter(lambda v, _: f"{v:.0e}".replace("e-0", "e-").replace("e+0", "e"))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


def fig_a9():
    g1 = io.read_table(io.TABLES / "phase3_G1_cmatch.csv")
    d1 = io.read_table(io.TABLES / "phase3_D1_naive.csv")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    a = ax[0]
    for rt, mk in (("1e-10", "o"), ("1e-12", "s")):
        d = g1[g1.rtol.astype(str).str.replace("1e-10", "1e-10") == rt] if False else \
            g1[np.isclose(g1.rtol.astype(float), float(rt), rtol=1e-6, atol=0.0)].sort_values("c")
        a.semilogy(d.c, d.T_relerr, mk + "-", color="#d62728", ms=4, lw=1,
                   label=f"T, rtol {rt}")
        a.semilogy(d.c, d.Y_relerr_max, mk + "--", color="#1f77b4", ms=4, lw=1,
                   label=f"max Y (Y>1e-6), rtol {rt}")
    a.axhline(1e-5, color="#d62728", lw=0.8, ls=":"); a.axhline(1e-4, color="#1f77b4", lw=0.8, ls=":")
    a.text(0.02, 1.3e-5, "G1 문턱 T 1e-5", fontsize=8, color="#d62728")
    a.text(0.02, 1.3e-4, "G1 문턱 Y 1e-4", fontsize=8, color="#1f77b4")
    sci(a); a.set_xlabel("진행변수 c"); a.set_ylabel("상대오차 (PFR z 도메인 vs 배치)")
    a.set_title("P3-G1/G2: c 매칭 오차"); a.legend(fontsize=7, loc="lower right")
    a.grid(alpha=0.3, which="both")
    a = ax[1]
    t = d1.t_s.to_numpy(float) * 1e3
    a.semilogy(t, d1.T_relerr, "-", color="#d62728", lw=1, label="T")
    a.semilogy(t, np.maximum(d1.Ymax_relerr.to_numpy(float), 1e-16), "-", color="#1f77b4",
               lw=0.8, label="max Y (Y>1e-6)")
    a.axvline(0.4673114, color="k", lw=0.8, ls="--")
    a.text(0.48, 1e-14, "τ_ign = 0.4673 ms", fontsize=8)
    sci(a); a.set_xscale("log"); a.xaxis.set_major_formatter(FMT)
    a.set_xlabel("체류시간 t [ms] (로그)"); a.set_ylabel("같은 t 에서의 상대오차")
    a.set_title("P3-D1 (diagnostic): naive 시간축 점별 오차, rtol 1e-10")
    a.legend(fontsize=8); a.grid(alpha=0.3, which="both")
    fig.suptitle("Phase 3 A9 — z 도메인 PFR (scipy Radau) vs 정압 배치 (CVODES), "
                 "T_in=1600 K, 1 atm, φ=1.0", fontsize=10)
    fig.tight_layout()
    p = io.FIGURES / "phase3_A9.png"; fig.savefig(p, dpi=150); plt.close(fig)
    print(f"  {p}")


def fig_g5():
    s = json.loads((io.TABLES / "phase3_chains_summary.json").read_text(encoding="utf-8"))
    pil = io.read_table(io.TABLES / "phase3_pilot_ncstr_stages.csv")
    Tref = s["G5"]["T_ref"]
    rows = []
    NS = [100, 200, 400, 800, 1600]
    eN = {int(k): v for k, v in s["G5"]["e"].items()}
    for N in (10, 1000):
        dd = pil[pil.N == N].sort_values("stage")
        eN[N] = float(dd.T_K.iloc[-1]) - Tref
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    a = ax[0]
    Ns = sorted(eN)
    for N in Ns:
        rows.append({"series": "e_N", "N": N, "x": N, "y": eN[N]})
    main = [N for N in Ns if N in NS]
    a.loglog(main, [abs(eN[N]) for N in main], "o-", color="#2ca02c", label="|e(N)| 본계산")
    a.loglog([10, 1000], [abs(eN[10]), abs(eN[1000])], "^", color="#ff7f0e",
             label="|e(N)| 파일럿 (N=10 은 e>0)")
    ref = abs(eN[1600]) * 1600 / np.array([10, 3000.0])
    a.loglog([10, 3000], ref, ":", color="k", lw=0.8, label="1차 기울기 (−1)")
    a.xaxis.set_major_formatter(FMT); sci(a)
    a.set_xlabel("N"); a.set_ylabel("|T_exit(N) − T_PFR| [K]")
    a.set_title("P3-G5: 출구 T 오차 (기준 = z 도메인 PFR)")
    a.legend(fontsize=7); a.grid(alpha=0.3, which="both")
    a = ax[1]
    rr = s["G5"]["ratios"]
    xs = [r["2N"] for r in rr]; ys = [r["ratio"] for r in rr]
    a.axhspan(0.40, 0.60, color="#2ca02c", alpha=0.15, label="판정 구간 [0.40, 0.60]")
    a.semilogx(xs, ys, "o-", color="k")
    for x, y in zip(xs, ys):
        a.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
        rows.append({"series": "ratio_e2N_over_eN", "N": x, "x": x, "y": y})
    a.axhline(0.5, color="k", lw=0.6, ls=":")
    a.xaxis.set_major_formatter(FMT)
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_xticks(xs)
    a.set_xlabel("2N"); a.set_ylabel("e(2N) / e(N)"); a.set_ylim(0.3, 0.8)
    a.set_title("P3-G5: 오차비 (1차 수렴 → 0.5)"); a.legend(fontsize=8); a.grid(alpha=0.3)
    a = ax[2]
    for N, col in zip(NS, ["#1f77b4", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"]):
        d = np.load(io.CHECKPOINTS / f"phase3_chain_N{N}_inlet.npz", allow_pickle=True)
        T = d["stage_T"]; t = (np.arange(T.size) + 1) * TAU_TOTAL / N
        a.plot(t * 1e3, T, "-", lw=1, color=col, label=f"N={N}")
        for k in range(T.size):
            rows.append({"series": f"stage_T_N{N}", "N": N, "x": t[k], "y": float(T[k])})
    z = io.read_table(io.TABLES / "phase3_pilot_z_trajectory.csv")
    a.plot(z.t_s * 1e3, z.T_K, "k--", lw=1.2, label="PFR (a)")
    a.set_xlim(0.2, 0.8); a.set_xlabel("체류시간 t [ms]"); a.set_ylabel("T [K]")
    a.set_title("단 출구 T (점화 구간 확대)"); a.legend(fontsize=7); a.grid(alpha=0.3)
    fig.suptitle(f"Phase 3 A10 — N단 CSTR → PFR, τ_total={TAU_TOTAL:.1e} s, "
                 f"T_PFR(L)={Tref:.4f} K", fontsize=10)
    fig.tight_layout()
    p = io.FIGURES / "phase3_G5.png"; fig.savefig(p, dpi=150); plt.close(fig)
    io.write_table(io.TABLES / "phase3_G5_figure.csv",
                   [{k: (f"{v:.9e}" if isinstance(v, float) else v) for k, v in r.items()}
                    for r in rows],
                   meta(purpose="phase3_G5.png 대응 자료 (x: N 또는 t[s], y: K 또는 비)",
                        T_ref_K=f"{Tref:.9f}"))
    print(f"  {p}")


if __name__ == "__main__":
    fig_a9()
    fig_g5()

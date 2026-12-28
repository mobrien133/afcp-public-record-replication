#!/usr/bin/env python3
"""
afcp_28_figure.py -- AFCP paper, Figure 1: weekly responses (panel A) and RCEs (panel B) over the number expected, winter 2024-25 against ten earlier winters.
INPUT   afcp_out/afcp23_daily.csv.gz and afcp23_age.csv.gz, by the rule in afcp_27_season.py.   OUTPUT  submission/figures_afcp_arpa/figure_1_r2.png, 6.5 in wide, 300 dpi, black line art.
GATE    responses, December 15, 2024 to January 18, 2025: 7873 recorded, ratio 0.734. RCEs, week of January 12, 2025: 2900 recorded, ratio 1.367.
RUN     python afcp_28_figure.py     (rewrites afcp_out/afcp27_*, which it reuses, with the same numbers)
"""
import contextlib, io, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
with contextlib.redirect_stdout(io.StringIO()): import afcp_27_season as S
H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, "submission", "figures_afcp_arpa"); os.makedirs(D, exist_ok=True)
W = {k: S.weekly(k).assign(ratio=lambda z: z.rec / z.exp) for k in ("resp", "rce")}; g = W["resp"]; g = g[(g.index >= "2024-12-15") & (g.index < "2025-01-19")]; z = W["rce"].loc[pd.Timestamp("2025-01-12")]
if g.rec.sum() != 7873 or abs(g.rec.sum() / g.exp.sum() - .734) > .0006 or z.rec != 2900 or abs(z.ratio - 1.367) > .0006: sys.exit("GATE FAIL")
K = np.arange(-11, 20); sun = lambda t: t - pd.Timedelta(days=(t.dayofweek + 1) % 7); x = pd.Timestamp("2024-12-15") + pd.to_timedelta(K * 7 + 3, unit="D")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, A = plt.subplots(2, 1, figsize=(6.5, 5.8), sharex=True)
for ax, k, nm in ((A[0], "resp", "A. Responses to final rejections"), (A[1], "rce", "B. Paid requests to reopen (RCEs)")):
    r = lambda y: [W[k].ratio.get(sun(pd.Timestamp(f"{y}-12-15")) + pd.Timedelta(weeks=int(i)), np.nan) for i in K]; E = np.array([r(y) for y in range(2014, 2024)])
    ax.fill_between(x, E.min(0), E.max(0), color="0.86", lw=0, label="Range, ten earlier winters"); ax.plot(x, np.median(E, 0), "k--", lw=1, label="Median, ten earlier winters"); ax.plot(x, r(2024), "k-o", lw=1.4, ms=3.4, label="October 2024 to April 2025"); ax.axhline(1, color="0.55", lw=.6, zorder=0)
    for d, t in (("2024-12-15", "Pilot\nended"), ("2025-01-19", "Fees\nrose")):
        ax.axvline(pd.Timestamp(d), color="k", lw=1, ls=":")
        if k == "resp": ax.text(pd.Timestamp(d) + pd.Timedelta(days=2), 1.62, t, va="top", ha="left", fontsize=9)
    ax.set_ylim(.4, 1.65); ax.set_yticks(np.arange(.4, 1.7, .2)); ax.set_ylabel("Filed / expected"); ax.set_title(nm, loc="left", fontsize=10); ax.set_xlim(x[0] - pd.Timedelta(days=5), x[-1] + pd.Timedelta(days=5))
A[1].xaxis.set_major_locator(matplotlib.dates.MonthLocator()); A[1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b\n%Y")); A[1].set_xlabel("Week of filing")
h, l = A[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncols=3, frameon=False, fontsize=9, bbox_to_anchor=(.53, -.005)); fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(os.path.join(D, "figure_1_r2.png"), dpi=300); print("GATE PASS\nFINISHED")

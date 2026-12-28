#!/usr/bin/env python3
"""
afcp_27_season.py -- AFCP paper: weekly after-final responses with season and trend held fixed, the outcome table by year, and Figure 1's data.
STATUS: added 2026-12-27, after the December 15 result was known (plan AFCP_PLAN_R2_ARPA, check like Brien et al. 2023). It is a check, not a rule.
MODEL   Poisson count of weekly after-final responses, October 5, 2014 to May 31, 2025 (last full week).
        Regressors: week-of-year effects (52), a linear trend, notice (October 1 to December 14, 2024), pilot over at the old fee
        (December 15, 2024 to January 18, 2025), new fee (January 19, 2025 on). Column 2 adds log expected responses with coefficient fixed at one.
        Standard errors: Newey-West, 8 lags. Placebo: the same model on data to the end of May of each earlier year, dates moved back.
RUN     python afcp_27_season.py     Reads afcp_out/afcp23_*.csv.gz. Writes afcp_out/afcp27_*.csv and afcp27_season.txt.
"""
import contextlib, io, os, sys
import numpy as np, pandas as pd
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "afcp_out") + os.sep
d = pd.read_csv(R + "afcp23_daily.csv.gz", parse_dates=["d"]); ag = pd.read_csv(R + "afcp23_age.csv.gz"); m = pd.read_csv(R + "afcp23_month.csv.gz", dtype={"au": str}); m["au"] = m.au.fillna("")


def weekly(ev, ref=(2022.5, 2024.0)):
    ix = pd.date_range("2010-01-01", d.d.max()); F = d.groupby("d").finals.sum().reindex(ix, fill_value=0).values.astype(float)
    q = ix.year + (ix.quarter - 1) / 4; nf = F[(q >= ref[0]) & (q <= ref[1])].sum()
    c = ag[(ag.q >= ref[0]) & (ag.q <= ref[1])].groupby("age")[ev].sum().reindex(range(183), fill_value=0).values / nf
    w = pd.DataFrame({"day": ix, "rec": d.groupby("d")[ev].sum().reindex(ix, fill_value=0).values, "exp": np.convolve(F, c)[:len(F)]})
    w["week"] = w.day - pd.to_timedelta((w.day.dt.dayofweek + 1) % 7, unit="D"); return w.groupby("week")[["rec", "exp"]].sum()


def pois(y, X, off, L=8):
    b = np.linalg.lstsq(X, np.log(y + .5) - off, rcond=None)[0]
    for _ in range(100):
        mu = np.exp(X @ b + off); s = np.linalg.solve(X.T @ (X * mu[:, None]), X.T @ (y - mu)); b = b + s
        if abs(s).max() < 1e-11: break
    else: sys.exit("no convergence")
    mu = np.exp(X @ b + off); U = X * (y - mu)[:, None]; S = U.T @ U
    for l in range(1, L + 1): G = U[l:].T @ U[:-l]; S += (1 - l / (L + 1)) * (G + G.T)
    B = np.linalg.inv(X.T @ (X * mu[:, None])); return b, np.sqrt(np.diag(B @ S @ B))


def design(ix, y0):
    """y0 = calendar year of the December date."""
    T = lambda s: pd.Timestamp(s); sun = lambda t: t - pd.Timedelta(days=(t.dayofweek + 1) % 7)
    n, a, f = sun(T(f"{y0}-10-01")) + pd.Timedelta(weeks=0), sun(T(f"{y0}-12-15")), sun(T(f"{y0}-12-15")) + pd.Timedelta(weeks=5)
    wk = np.minimum((ix.dayofyear - 1) // 7, 51); D = (wk.values[:, None] == np.arange(52)).astype(float)
    return np.c_[(ix >= n) & (ix < a), (ix >= a) & (ix < f), ix >= f, (np.arange(len(ix)) - len(ix) / 2) / 52, D].astype(float)


# self-test: planted effects of -0.30 and -0.10 come back from data with a season and a trend
_i = pd.date_range("2014-10-05", "2025-05-25", freq="7D"); _X = design(_i, 2024); _t = np.r_[0, -.3, -.1, .02, 8 + .2 * np.sin(np.arange(52) / 8)]
_b, _ = pois(np.exp(_X @ _t), _X, np.zeros(len(_i)))
if abs(_b[:3] - [0, -.3, -.1]).max() > 1e-6: sys.exit("SELF-TEST FAIL")
if m.n.sum() != 3916527: sys.exit("GATE FAIL")
print("SELF-TEST PASS\nGATE PASS 3916527"); G = weekly("resp")
x = G[(G.index >= "2024-12-15") & (G.index < "2025-01-19")].sum(); z = G[(G.index >= "2024-11-10") & (G.index < "2024-12-15")].sum()
if abs(np.log(x.rec / x.exp) - np.log(z.rec / z.exp) + .340) > .0006: sys.exit("GATE FAIL break")
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    N = ["notice, Oct 1 to Dec 14", "pilot over, old fee", "new fee, Jan 19 on"]; out = []
    print("WEEKLY RESPONSES, Poisson, week-of-year effects and linear trend; log points (Newey-West, 8 lags)")
    for y0 in range(2024, 2017, -1):
        W = G[(G.index >= "2014-10-05") & (G.index <= f"{y0+1}-05-25")]; X = design(W.index, y0)
        for nm, off in (("counts", np.zeros(len(W))), ("counts over expected", np.log(W.exp.values))):
            b, s = pois(W.rec.values.astype(float), X, off)
            print(f"December {y0}  {nm:21s} weeks {len(W)}  " + "  ".join(f"{N[i]} {b[i]:+.3f} ({s[i]:.3f})" for i in range(3)) + f"  trend per year {b[3]:+.3f}")
            out.append(dict(december=y0, model=nm, weeks=len(W), **{k: v for i, a in enumerate(("notice", "gap", "fee")) for k, v in ((a, b[i]), (a + "_se", s[i]))}))
    pd.DataFrame(out).to_csv(R + "afcp27_season.csv", index=False)
    print("\nREJECTIONS OF JANUARY TO MAY, percent, by year")
    V = ["resp182", "req182", "all365", "rce365", "aba365", "anyall365", "resolved182", "resolved365", "days365"]; r = {}
    for y in range(2011, 2026):
        s = m[m.month.between(f"{y}-01", f"{y}-05")]; q = s[V].sum() / s.n.sum(); q[V[:-1]] *= 100; q["finals"] = s.n.sum(); r[y] = q
    r = pd.DataFrame(r).T; print(r.round(1).to_string()); r.round(4).to_csv(R + "afcp27_year.csv")
    o = G[(G.index >= "2014-09-07") & (G.index <= "2025-05-25")]; o = o.assign(ratio=o.rec / o.exp); o.to_csv(R + "afcp27_week.csv")
    print("\nFIGURE 1 weeks\n", o[o.index >= "2024-10-01"].ratio.round(3).to_string())
print(buf.getvalue()); open(R + "afcp27_season.txt", "w").write(buf.getvalue()); print("FINISHED")

#!/usr/bin/env python3
"""
afcp_33_revision.py -- AFCP paper: calculations added for the second draft, after the outside review of 2026-12-27. All were done after the main results were known.
  A  the fall in responses: one definition (A.NE only), other reference periods for the expected number, the last-week rush left out, the same week in earlier years on one Sunday rule
  B  RCEs before the fee increase, week by week against earlier winters
  C  outcomes of rejections of January to May 2024 and 2025 with standard errors by art unit, split by whether the application had an earlier RCE
  D  exposure estimates with technology-center effects and earlier response rates
  E  examiners: other definitions of the outcome, raw and adjusted correlations, and experience with art-unit-by-quarter effects
RUN    python afcp_33_revision.py --data <metering_out>     also builds afcp33_examiner_cells.csv.gz (random examiner numbers, key not kept)
       python afcp_33_revision.py                           from the files in afcp_out alone
SUNDAY RULE  the week of an event is the one that holds December 15 (Sunday on or before it), as in Figure 1 and Online Tables B2 and B3.
GATE   3,916,527 finals; break at December 15, 2024 of -0.340; examiner share 0.3110 on the published definition. Stops if any differs. Writes afcp_out/afcp33_*. ASCII.
"""
import argparse, contextlib, io, json, os, sys
import numpy as np, pandas as pd
import afcp_24_examiners as X
R = X.OUT + os.sep; p = argparse.ArgumentParser(); p.add_argument("--data"); A = p.parse_args(); O = {}
with contextlib.redirect_stdout(io.StringIO()):
    import afcp_27_season as S          # its model and self-test; it rewrites afcp27_* with the same numbers
d, ag, m = S.d, S.ag, S.m; T = pd.Timestamp; WK = pd.Timedelta(weeks=1); sun = lambda t: t - pd.Timedelta(days=(t.dayofweek + 1) % 7)
if not X.selftest(): sys.exit("self-test failed")
if m.n.sum() != 3916527: sys.exit("GATE FAIL finals")


def series(col, dd, aa, ref=(2022.5, 2024.0)):
    ix = pd.date_range("2010-01-01", d.d.max()); F = d.groupby("d").finals.sum().reindex(ix, fill_value=0).values.astype(float) if dd is not d and "finals" not in dd else dd.groupby("d").finals.sum().reindex(ix, fill_value=0).values.astype(float)
    q = ix.year + (ix.quarter - 1) / 4; nf = F[(q >= ref[0]) & (q <= ref[1])].sum(); c = aa[(aa.q >= ref[0]) & (aa.q <= ref[1])].groupby("age")[col].sum().reindex(range(183), fill_value=0).values / nf
    w = pd.DataFrame({"rec": dd.groupby("d")[col].sum().reindex(ix, fill_value=0).values, "exp": np.convolve(F, c)[:len(F)]}, index=ix); w["week"] = ix - pd.to_timedelta((ix.dayofweek + 1) % 7, unit="D"); return w.groupby("week").sum()


def brk(G, t, k=5): a, b = G[(G.index >= t) & (G.index < t + k * WK)].sum(), G[(G.index < t) & (G.index >= t - k * WK)].sum(); return float(np.log(a.rec / a.exp) - np.log(b.rec / b.exp))


def model(G, y0=2024, drop=()):
    W = G[(G.index >= "2014-10-05") & (G.index <= f"{y0+1}-05-25")]; D = S.design(W.index, y0); k = ~W.index.isin([T(z) for z in drop]); b, s = S.pois(W.rec.values[k].astype(float), D[k], np.log(W.exp.values[k])); return [float(v) for z in ((b[1], s[1]), (b[2], s[2])) for v in z]


buf = []
def say(s=""): print(s, flush=True); buf.append(str(s))

say("A. RESPONSES"); G = series("resp", d, ag); dec = T("2024-12-15")
if abs(brk(G, dec) + .3397) > .0002: sys.exit("GATE FAIL break")
e, f = pd.read_csv(R + "afcp32_daily.csv.gz", parse_dates=["d"]), pd.read_csv(R + "afcp32_age.csv.gz"); H = series("ane_n", e, f); O["one_code"] = dict(brk=brk(H, dec), model=model(H)); tm = pd.read_csv(R + "afcp32_timing.csv", index_col=0).loc["All"]; O["no_code"] = [int(tm["no A.NE"]), int(tm.requests)]
say("  ordinary response code alone: break %.4f; model, five weeks and later %s; requests without that code %d of %d" % (O["one_code"]["brk"], np.round(O["one_code"]["model"], 4), *O["no_code"]))
O["refs"] = {}
for nm, r in (("July 2022 to March 2024", (2022.5, 2024.0)), ("2018 and 2019", (2018.0, 2019.75)), ("2021 and 2022", (2021.0, 2022.75)), ("April 2023 to March 2024", (2023.25, 2024.0))): Z = series("resp", d, ag, r); O["refs"][nm] = model(Z) + [brk(Z, dec)]; say("  expected number from %-26s %s" % (nm, np.round(O["refs"][nm], 4)))
O["norush"] = model(G, drop=["2024-12-08"]); say("  last week of the pilot left out: %s" % np.round(O["norush"], 4)); u = G[(G.index < "2024-12-08") & (G.index >= "2024-11-03")].sum(); v = G[(G.index >= "2024-12-15") & (G.index < "2025-01-19")].sum(); O["norush_break"] = float(np.log(v.rec / v.exp) - np.log(u.rec / u.exp)); say("  break with the five weeks to December 7 as base: %.4f" % O["norush_break"])
E = {"resp": G, "rce": series("rce", d, ag), "allowance": series("allowance", d, ag)}; O["same_week"] = {}
for k in (5, 10):
    for ev, Z in E.items(): q = [brk(Z, sun(T(f"{y}-12-15")), k) for y in range(2014, 2024)]; O["same_week"][f"{ev}{k}"] = [min(q), max(q)]; say("  %-9s %2d weeks: December 2024 %+.3f; same week of 2014 to 2023, %+.3f to %+.3f" % (ev, k, brk(Z, dec, k), min(q), max(q)))
say("\nB. RCES, recorded over expected, five weeks from the week of December 15; the last is the final week before the fee rose in 2025"); O["rce_weeks"] = {}
for y in range(2014, 2025): t = sun(T(f"{y}-12-15")); q = [E["rce"].loc[t + i * WK] for i in range(5)]; O["rce_weeks"][str(y)] = [float(z.rec / z.exp) for z in q] + [float(sum(z.rec for z in q) / sum(z.exp for z in q))]; say("  %d  %s" % (y, np.round(O["rce_weeks"][str(y)], 3)))
z = E["rce"].loc[T("2025-01-12")]; O["rce_last"] = [int(z.rec), round(float(z.exp), 1)]; say("  week of January 12, 2025: %d recorded, %.0f expected" % tuple(O["rce_last"]))

O["rush"] = {}
for k in ("resp", "rce"):
    V = E[k][(E[k].index >= "2014-10-05") & (E[k].index <= "2025-05-25")]; D = S.design(V.index, 2024); b, s_ = S.pois(V.rec.values.astype(float), D, np.log(V.exp.values)); q = V[D[:, 1] == 1]; five = [(lambda z: z.rec.sum() / z.exp.sum())(E[k].loc[sun(T(f"{y}-12-15")):sun(T(f"{y}-12-15")) + 4 * WK]) for y in range(2014, 2025)]
    O["rush"][k] = dict(gap=float(b[1]), gap_se=float(s_[1]), fee=float(b[2]), fee_se=float(s_[2]), filings=float(q.rec.sum() * (1 - np.exp(-b[1]))), against_median=float((five[-1] - np.median(five[:10])) * q.exp.sum())); say("  %-4s season and trend: five weeks %+.3f (%.3f), later %+.3f (%.3f); filings above the model in the five weeks %.0f; above the median of ten earlier winters %.0f" % (k, *list(O["rush"][k].values())))
O["nofee"] = {k: model(E[k], drop=["2025-01-12"]) for k in ("resp", "rce")}; say("  last week before the fee rise left out (added after the second review): responses %s; RCEs %s" % (np.round(O["nofee"]["resp"], 4), np.round(O["nofee"]["rce"], 4)))
q = m[m.month.str[5:7].isin(["02", "03", "04", "05"])]; q = q.groupby(q.month.str[:4])[["n", "resp182"]].sum(); O["febmay"] = {y: [int(q.resp182[y]), int(q.n[y])] for y in ("2024", "2025")}; say("  rejections of February to May, response within 182 days: %s" % {y: [a, b, round(100 * a / b, 2)] for y, (a, b) in O["febmay"].items()})
for n_ in (3, 5): u = {k: (lambda r: (r[-1] - np.median(r[-1 - n_:-1])) * E[k].loc[dec:dec + 4 * WK].exp.sum())([(lambda z: z.rec.sum() / z.exp.sum())(E[k].loc[sun(T(f"{y}-12-15")):sun(T(f"{y}-12-15")) + 4 * WK]) for y in range(2014, 2025)]) for k in ("resp", "rce")}; O["median%d" % n_] = [float(u["rce"]), float(-u["resp"])]; say("  against the median of the last %d winters: %.0f more RCEs, %.0f fewer responses, %.0f percent" % (n_, u["rce"], -u["resp"], -100 * u["rce"] / u["resp"]))
say("\nC. OUTCOMES, percentage points, January to May 2025 against 2024 (standard error by art unit)"); m["noallow365"] = m.resolved365 - m.anyall365; V = ["resp182", "all365", "rce365", "aba365", "anyall365", "noallow365", "resolved182", "resolved365", "days365"]; O["outcomes"] = {}
def change(z, y, a=2024, b=2025):
    P, Q = [z[z.month.between(f"{t}-01", f"{t}-05")].groupby("au")[["n", y]].sum() for t in (a, b)]; i = P.index.union(Q.index); P, Q = P.reindex(i, fill_value=0), Q.reindex(i, fill_value=0); pa, pb = P[y].sum() / P.n.sum(), Q[y].sum() / Q.n.sum(); e = (Q[y] - pb * Q.n) / Q.n.sum() - (P[y] - pa * P.n) / P.n.sum(); c = 1 if y == "days365" else 100; return [c * float(v) for v in (pa, pb, pb - pa, np.sqrt((e ** 2).sum()))]
for nm, z in (("all", m), ("no earlier RCE", m[m.later == 0]), ("earlier RCE", m[m.later == 1])):
    O["outcomes"][nm] = {y: change(z, y) for y in V}; O["outcomes"][nm]["n"] = [int(z[z.month.between(f"{t}-01", f"{t}-05")].n.sum()) for t in (2024, 2025)]; say("  " + nm + "  finals %d, %d" % tuple(O["outcomes"][nm]["n"]))
    for y in V: say("    %-12s %7.2f %7.2f  %+6.2f (%.2f)" % (y, *O["outcomes"][nm][y]))
q = m[m.month.str[5:7].astype(int) <= 5]; q = q.groupby(q.month.str[:4])[["n", "noallow365", "aba365"]].sum(); O["noallow_year"] = {k: round(float(v), 3) for k, v in (100 * q.noallow365 / q.n).diff().loc["2013":"2025"].items()}; say("  yearly change in resolved without an allowance: %s" % O["noallow_year"])
O["tier_year"] = {}
for l in (0, 1):
    q = m[(m.later == l) & (m.month.str[5:7].astype(int) <= 5)]; q = q.groupby(q.month.str[:4])[["n", "aba365", "rce365"]].sum(); c = (100 * q.div(q.n, axis=0)).diff().loc["2013":"2025"]; O["tier_year"][str(l)] = {k: [round(float(v), 2) for v in c[k]] for k in ("aba365", "rce365")}; say("  earlier RCE %d, yearly change 2013 to 2025: abandonment %s; RCE %s" % (l, O["tier_year"][str(l)]["aba365"], O["tier_year"][str(l)]["rce365"]))

def score(z, y, v): q = z[z.month.between(f"{y}-01", f"{y}-05")].groupby("au")[["n", v]].sum(); r = q[v].sum() / q.n.sum(); return r, (q[v] - r * q.n) / q.n.sum()
def contrast(v, y): P = [(s_, *score(m[m.later == l], t, v)) for l, a in ((1, 1), (0, -1)) for t, b in ((y, 1), (y - 1, -1)) for s_ in (a * b,)]; e_ = pd.concat([s_ * x for s_, _, x in P]).groupby(level=0).sum(); return 100 * float(sum(s_ * r for s_, r, _ in P)), 100 * float(np.sqrt((e_ ** 2).sum()))
O["contrast"] = {}; say("  difference in the change, earlier RCE less no earlier RCE (standard error by art unit), and its range in 2013 to 2024")
for v in ("resp182", "all365", "rce365", "aba365", "anyall365", "noallow365", "resolved182", "resolved365"): b_, s_ = contrast(v, 2025); h_ = [contrast(v, y)[0] for y in range(2013, 2025)]; O["contrast"][v] = [b_, s_, min(h_), max(h_), h_[-1]]; say("    %-12s %+.2f (%.2f)   %+.2f to %+.2f, 2024 %+.2f" % (v, *O["contrast"][v]))
say("\nD. CHANGE PER UNIT OF PILOT USE, 2025 against 2024"); C = ["n", "resp182", "req182", "all365", "rce365", "resolved182", "resolved365"]; cell = lambda a, b: m[m.month.between(a, b)].groupby("au")[C].sum(); U, B0 = cell("2022-07", "2023-12"), cell("2020-01", "2022-06"); O["use"] = {}
def use(y, tc, early):
    a, b = cell(f"{y-1}-01", f"{y-1}-05"), cell(f"{y}-01", f"{y}-05"); k = [i for i in U.index if i and U.n[i] >= 50 and i in a.index and i in b.index and a.n[i] >= 20 and b.n[i] >= 20 and (not early or (i in B0.index and B0.n[i] >= 50))]; Z = [np.ones(len(k)), (U.req182 / U.n)[k].values]
    if early: Z.append((B0.resp182 / B0.n)[k].values)
    if tc: s = pd.Series(k).str[:2]; Z += [(s == c).values.astype(float) for c in sorted(s.unique())[1:]]
    Z = np.column_stack(Z); w = (a.n * b.n / (a.n + b.n))[k].values; Bi = np.linalg.inv(Z.T @ (Z * w[:, None])); o = {}
    for v in C[1:]: y_ = (b[v] / b.n - a[v] / a.n)[k].values; be = Bi @ (Z.T @ (w * y_)); s = Z * ((y_ - Z @ be) * w)[:, None]; o[v] = [float(be[1]), float(np.sqrt((Bi @ (s.T @ s) @ Bi)[1, 1]))]
    return dict(units=len(k), **o)
for nm, a in (("no controls", (0, 0)), ("technology center", (1, 0)), ("technology center and response rate, 2020 to June 2022", (1, 1))): O["use"][nm] = use(2025, *a); say("  %-55s %s" % (nm, {k: np.round(v, 4).tolist() for k, v in O["use"][nm].items()}))

say("\nE. EXAMINERS")
if A.data:
    Q = pd.read_csv(os.path.join(A.data, "afcp_episodes.csv"), dtype={"app_num": str, "art_unit": str, "examiner_key": str}, parse_dates=["foa_date"], low_memory=False); au, s = Q.art_unit.fillna(""), Q.app_num.str[:2]
    Q = Q[(Q.disposition == "considered") & (Q.path != "pending") & Q.examiner_key.notna() & ~(au.str.startswith("29") | au.isin(["1661", "1662"]) | s.isin(["29", "35"]))]; nm = Q.examiner_key.unique(); num = pd.Series(np.random.default_rng().permutation(len(nm)) + 1, index=nm)
    Q = Q.assign(examiner=Q.examiner_key.map(num), quarter=Q.foa_date.dt.year + (Q.foa_date.dt.quarter - 1) / 4); Q.groupby(["examiner", "art_unit", "quarter", "path"]).size().unstack(fill_value=0).reset_index().rename(columns={"allowance_anomaly": "later_allowance"})[["examiner", "art_unit", "quarter", "allowance", "later_allowance", "rce", "abandon"]].to_csv(R + "afcp33_examiner_cells.csv.gz", index=False)
K = pd.read_csv(R + "afcp33_examiner_cells.csv.gz", dtype={"art_unit": str}); PATH = ["allowance", "later_allowance", "rce", "abandon"]; L = K.melt(["examiner", "art_unit", "quarter"], PATH, "path", "k"); L = L[L.k > 0]; L = L.loc[L.index.repeat(L.k)].rename(columns={"examiner": "x", "art_unit": "au", "quarter": "q"}).reset_index(drop=True); O["examiners"] = {}
for nm, keep, one in (("allowance or RCE", PATH[:1] + PATH[2:3], PATH[:1]), ("later allowances added", PATH[:3], PATH[:2]), ("any ending, RCE or not", PATH, ["rce"])):
    Z = L[L.path.isin(keep)].copy(); Z["y0"] = Z.path.isin(one).astype(float); Z["y"] = Z.y0 - Z.groupby("q").y0.transform("mean"); t = X.twoway(X.linked(Z)); O["examiners"][nm] = {k: float(t[k]) for k in ("grants", "examiners", "art_units", "examiner", "art_unit", "cov")}; say("  %-24s %s" % (nm, {k: round(v, 4) for k, v in O["examiners"][nm].items()}))
if abs(O["examiners"]["allowance or RCE"]["examiner"] - .3110) > .0001: sys.exit("GATE FAIL examiners")
Z = L[L.path.isin(["allowance", "rce"])].copy(); Z["raw"] = (Z.path == "allowance").astype(float); Z["net"] = Z.raw - Z.groupby(["au", "q"]).raw.transform("mean"); O["corr"] = {}
for v in ("raw", "net"):
    c = Z.groupby(["x", "au"])[v].agg(["mean", "size"]).reset_index(); c = c[c["size"] >= 20].sort_values(["x", "size", "au"], ascending=[True, False, True]); c["o"] = c.groupby("x").cumcount(); w = c[c.o < 2].pivot(index="x", columns="o", values="mean").dropna(); r = w.corr().iloc[0, 1]; h = 1.96 / np.sqrt(len(w) - 3); O["corr"][v] = [len(w), float(r), float(np.tanh(np.arctanh(r) - h)), float(np.tanh(np.arctanh(r) + h))]; say("  correlation of the two rates, %s: %s" % (v, np.round(O["corr"][v], 3)))
c = pd.read_csv(R + "afcp31_examiner_cells.csv.gz", dtype={"art_unit": str}); c = c[(c.record_start >= 2004) & (c.quarter >= c.record_start)]; c["t"] = c.quarter - c.record_start; O["experience"] = {}
for nm, z in (("before October 2020", c[c.quarter < 2020.75]), ("from October 2020", c[c.quarter >= 2020.75])):
    g = z.groupby(["art_unit", "quarter"]); n = g.n.transform("sum"); y = z.allowed / z.n - g.allowed.transform("sum") / n; x = z.t - (z.t * z.n).groupby([z.art_unit, z.quarter]).transform("sum") / n; b = (z.n * x * y).sum() / (z.n * x * x).sum(); u = (z.n * x * (y - b * x)).groupby(z.examiner).sum(); k = z.examiner.nunique(); se = np.sqrt((u ** 2).sum() * k / (k - 1)) / (z.n * x * x).sum(); O["experience"][nm] = [100 * float(b), 100 * float(se)]; say("  experience with art-unit-by-quarter effects, %s: %+.3f points a year (%.3f)" % (nm, 100 * b, 100 * se))
json.dump(O, open(R + "afcp33_revision.json", "w"), indent=1); open(R + "afcp33_revision.txt", "w").write("\n".join(buf) + "\n"); say("FINISHED")

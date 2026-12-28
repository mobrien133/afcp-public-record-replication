#!/usr/bin/env python3
"""
afcp_20_episode_checks.py -- AFCP paper: checks on afcp_episodes.csv for the starting note of 2026-12-26.

  A  terminal outcome by recorded decision (Table B.12), and requests that carry no recorded decision
  B  days from the final rejection to a recorded RCE, once and with the response lag added twice
  C  examiners who appear in more than one art unit
  D  share of final rejections that draw an after-final response within 182 days
  E  after-final responses by calendar week against the number expected from the 2022-24 response curve
GATE  2,483,372 rounds; 350,504 considered; 176,173 considered and ended by an RCE. Stops if any differs.
NOTE  examiner and art unit are one value per application in the source (metering_01, design reality 1).
      D and E use the final-rejection counts already in tp_out (tp02_daily.csv, tp08_month.csv). Art units 29xx are left out there.
RUN   python afcp_20_episode_checks.py --selftest
      python afcp_20_episode_checks.py --data "E:\\Storage\\Google Drive\\Dissertation\\metering_out"
Writes afcp_out/afcp20_*.{txt,csv} in the repository. Reads only elsewhere. ASCII. Needs numpy and pandas.
"""
import argparse, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "afcp_out")
L = []


def say(s=""):
    print(s, flush=True); L.append(str(s))


def expected(finals, curve):
    """Responses expected each day: finals per day convolved with the share responding a days later."""
    return np.convolve(finals, curve)[:len(finals)]


def selftest():
    f = np.zeros(10); f[2] = 100; c = np.array([0, .1, .2]); e = expected(f, c)
    ok = e[3] == 10 and e[4] == 20 and abs(e.sum() - 30) < 1e-9
    u = pd.DataFrame({"x": ["a", "a", "b"], "au": ["1", "2", "1"]}).groupby("x").au.nunique(); ok &= int((u > 1).sum()) == 1
    print("SELF-TEST", "PASS" if ok else "FAIL"); return ok


def main():
    p = argparse.ArgumentParser(); p.add_argument("--data"); p.add_argument("--selftest", action="store_true"); a = p.parse_args()
    if not selftest(): sys.exit("self-test failed; nothing written")
    if a.selftest: return
    E = pd.read_csv(os.path.join(a.data, "afcp_episodes.csv"), dtype={"app_num": str, "art_unit": str, "examiner_key": str}, parse_dates=["foa_date"])
    E["disposition"] = E.disposition.fillna("none"); con = E.disposition == "considered"
    got = (len(E), int(con.sum()), int((con & (E.path == "rce")).sum()))
    if got != (2483372, 350504, 176173): sys.exit("GATE FAIL: %s" % (got,))
    os.makedirs(OUT, exist_ok=True); say("GATE PASS: rounds, considered, considered then RCE = %s" % (got,))
    E["foar"] = E.foa_date + pd.to_timedelta(E.days_foa_foar, unit="D")

    say("\nA. Ending by recorded decision"); T = pd.crosstab(E.path, E.disposition, margins=True); say(T.to_string()); T.to_csv(os.path.join(OUT, "afcp20_ledger.csv"))
    say("\nRequest on file against recorded decision"); say(pd.crosstab(E.disposition, E.episode_type, margins=True).to_string())
    q = E[(E.episode_type == "afcp") & (E.disposition == "none")]; say("requests with no recorded decision, by response year: " + str({int(k): int(v) for k, v in q.foar.dt.year.value_counts().sort_index().items()}))

    say("\nB. Days from the final rejection to a recorded RCE"); r = E[E.path == "rce"]
    for nm, x in (("all", r), ("considered", r[r.disposition == "considered"]), ("declined", r[r.disposition == "declined"])):
        t = x.days_to_terminal; say("  %-10s n %9d  median %3d  over 182 days %.4f  over 186 days %.4f  over 182 with the lag added twice %.4f" % (nm, len(x), t.median(), (t > 182).mean(), (t > 186).mean(), (t + x.days_foa_foar > 182).mean()))

    say("\nC. Examiner of record in more than one art unit"); g = E[con & (E.foa_date >= "2013-05-19") & E.examiner_key.notna()]
    u = g.groupby(["examiner_key", "art_unit"]).size().rename("n").reset_index()
    for mn in (10, 1):
        v = u[u.n >= mn]; c = v.groupby("examiner_key").size(); m = v[v.examiner_key.isin(c[c > 1].index)]
        say("  units with %2d+ grants: %5d units, %5d examiners, %4d in more than one art unit, holding %6d grants in %3d of %3d art units" % (mn, len(v), len(c), (c > 1).sum(), m.n.sum(), m.art_unit.nunique(), v.art_unit.nunique()))
    k = E.groupby("app_num").agg(n=("foa_date", "size"), ex=("examiner_key", "nunique"), au=("art_unit", "nunique")); k = k[k.n > 1]
    say("  applications with two or more rounds: %d; with more than one examiner: %d; with more than one art unit: %d" % (len(k), (k.ex > 1).sum(), (k.au > 1).sum()))
    D = g[g.path.isin(["allowance", "rce"])].copy(); D["y"] = (D.path == "allowance").astype(float); D["y"] -= D.groupby(["art_unit", D.foa_date.dt.to_period("Q").astype(str)]).y.transform("mean")
    s = D.groupby(["examiner_key", "art_unit"]).y.agg(["mean", "size"]).reset_index(); s = s[s["size"] >= 20]; s["o"] = s.groupby("examiner_key").cumcount(); w = s[s.o < 2].pivot(index="examiner_key", columns="o", values="mean").dropna()
    say("  first look: %d examiners with 20+ resolved grants in two art units; correlation of their two rates, net of art unit by quarter: %.3f" % (len(w), w.corr().iloc[0, 1]))

    say("\nD. Share of final rejections drawing an after-final response within 182 days (art units 29xx left out)")
    Z = E[E.art_unit.str[:2] != "29"]; Z = Z[Z.days_foa_foar.between(0, 182)]
    m = pd.read_csv(os.path.join(HERE, "tp_out", "t8", "tp08_month.csv")).groupby("month").agg(finals=("n", "sum"), rce365=("y365", "sum")); m["responses"] = Z.groupby(Z.foa_date.dt.strftime("%Y-%m")).size(); m = m[m.index <= "2025-11"]
    m["response_share"] = m.responses / m.finals; m["rce_share"] = m.rce365 / m.finals; m.round(4).to_csv(os.path.join(OUT, "afcp20_response_month.csv")); base = None
    for x, y in (("2022-08", "2024-06"), ("2024-07", "2024-09"), ("2024-10", "2024-12"), ("2025-01", "2025-11")):
        z = m.loc[x:y]; f = z.finals.sum(); sh = z.responses.sum() / f; base = sh if base is None else base
        say("  %s to %s  finals %7d  responses %7d  share %.4f  fewer than at the first share %6d   RCE within 365 days %.4f" % (x, y, f, z.responses.sum(), sh, base * f - z.responses.sum(), z.rce365.sum() / f))
    d = pd.read_csv(os.path.join(HERE, "tp_out", "t7", "tp02_daily.csv")); d["day"] = pd.to_datetime(d.day); d["n"] = d.n0 + d.n1; d = d[d.day >= "2010-04-01"]
    h = pd.DataFrame({"finals": d.groupby(d.day.dt.to_period("Q")).n.sum(), "rce": d.groupby(d.day.dt.to_period("Q"))[["y0", "y1"]].sum().sum(axis=1), "responses": Z.groupby(Z.foa_date.dt.to_period("Q")).size()}).dropna()
    h["response_share"] = h.responses / h.finals; h["rce_share"] = h.rce / h.finals; h.round(4).to_csv(os.path.join(OUT, "afcp20_response_quarter.csv")); say("  around the launch:"); say(h.loc["2011Q1":"2014Q4"].round(4).to_string())
    U = pd.read_csv(os.path.join(HERE, "tp_out", "t8", "tp08_units.csv"), dtype={"au": str}); gr = U.groupby("au").g.first(); N = U.groupby(["g", "w"]).n.sum().unstack("w"); zz = Z.assign(g=Z.art_unit.map(gr))
    c = lambda x, y: zz[(zz.foa_date >= x) & (zz.foa_date <= y)].groupby("g").size()
    b, e = c("2022-08-01", "2024-07-31") / N.lead, c("2025-01-19", "2025-03-31") / N.post
    for i, nm in ((0, "low"), (1, "middle"), (2, "high")): say("  art units by pilot use, %-6s third: %.4f to %.4f, change %+.4f" % (nm, b[i], e[i], e[i] - b[i]))

    say("\nE. After-final responses by week of filing, recorded over expected"); ix = pd.date_range("2021-01-01", "2025-03-31"); F = d.groupby("day").n.sum().reindex(ix, fill_value=0).values.astype(float)
    ref = Z[(Z.foa_date >= "2022-08-01") & (Z.foa_date <= "2024-05-31")]; curve = np.bincount(ref.days_foa_foar.astype(int), minlength=183)[:183] / F[(ix >= "2022-08-01") & (ix <= "2024-05-31")].sum()
    W = pd.DataFrame({"day": ix, "recorded": Z[Z.foa_date >= ix[0]].groupby("foar").size().reindex(ix, fill_value=0).values, "expected": expected(F, curve)})
    def ratio(x, y): v = W[(W.day >= x) & (W.day <= y)]; return v.recorded.sum(), v.expected.sum(), v.recorded.sum() / v.expected.sum()
    for x, y, nm in (("2024-10-01", "2024-11-09", "after the notice"), ("2024-11-10", "2024-12-14", "last five weeks"), ("2024-12-15", "2025-01-18", "pilot over, old fee"), ("2025-01-19", "2025-02-28", "new fee"), ("2025-03-01", "2025-03-31", "new fee")):
        v = ratio(x, y); o = [ratio(*(str((pd.Timestamp(t) - pd.DateOffset(years=k)).date()) for t in (x, y)))[2] for k in (1, 2)]
        say("  %s to %s  %-20s recorded %6d  expected %6.0f  ratio %.3f   one and two years earlier %.3f %.3f" % (x, y, nm, v[0], v[1], v[2], *o))
    G = W[W.day >= "2022-10-02"].copy(); G["week"] = G.day - pd.to_timedelta((G.day.dt.dayofweek + 1) % 7, unit="D"); G = G.groupby("week")[["recorded", "expected"]].sum(); G.round(1).to_csv(os.path.join(OUT, "afcp20_response_week.csv"))
    def brk(t, k=5): t = pd.Timestamp(t); dt = pd.Timedelta(weeks=k); x = G[(G.index >= t) & (G.index < t + dt)].sum(); y = G[(G.index < t) & (G.index >= t - dt)].sum(); return np.log(x.recorded / x.expected) - np.log(y.recorded / y.expected)
    pl = np.array([brk(t) for t in G.index if pd.Timestamp("2022-11-10") <= t <= pd.Timestamp("2024-08-20")])
    say("  five weeks after against five before: Dec 15, 2024 %+.3f; Jan 19, 2025 %+.3f; same week a year earlier %+.3f; %d other weeks run %+.3f to %+.3f" % (brk("2024-12-15"), brk("2025-01-19"), brk("2023-12-17"), len(pl), pl.min(), pl.max()))
    open(os.path.join(OUT, "afcp20_summary.txt"), "w").write("\n".join(L) + "\n"); print("\nFINISHED: " + OUT)


if __name__ == "__main__": main()

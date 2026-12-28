#!/usr/bin/env python3
"""
afcp_24_examiners.py -- AFCP paper: count ledger, examiner differences and tenure on utility applications.

LOCKED DESIGN (fixed 2026-12-26, before the estimates were seen)
  Sample    afcp_episodes.csv without design or plant cases (art units 29xx, 1661, 1662; application series 29, 35).
  A Ledger  endings of granted requests by year of the response; pilot requests with no recorded decision shown on their own.
  B Movers  granted requests ended by an allowance or an RCE; outcome 1 for an allowance, net of year-by-quarter means. Two-way model,
            examiner of record and art unit, on the largest set linked by examiners in more than one art unit, examiners and art units with
            two or more grants. Variances weighted by grants and corrected by leaving out one grant at a time (Kline, Saggio and Solvsten 2020).
            AMENDED after the first run, which returned infinite values for four of the five samples: art units joined to the rest through one
            examiner cannot be corrected, so only art units that stay linked when any one examiner is removed are kept (their stationary
            examiners stay in), as Kline, Saggio and Solvsten require. The simpler check is the correlation of one examiner's two rates.
            Repeated for final rejections before and from October 2020, and for application series 17 and later against earlier ones.
  C Tenure  measured at the final rejection. Start = first quarter of the first four in a row with three or more office actions each on cases
            under that name (afcp21_examiner.csv.gz), so one inherited case cannot set it. Starts before 2004 are cut off by the record and kept apart.
            Linear probability model with art unit and quarter effects, clustered by examiner. The gradient is kept only if the post-2004 starters show
            it with t above 3 in both halves of the period (before and from October 2020).
  Limit     the source holds one examiner per application, the latest one. "Examiner" means examiner of record throughout.
GATE  2,483,372 rounds, 350,504 considered, 176,173 considered and ended by an RCE.
RUN   python afcp_24_examiners.py --selftest
      python afcp_24_examiners.py --data "E:\\Storage\\Google Drive\\Dissertation\\metering_out"
Writes afcp_out/afcp24_*. ASCII. Needs numpy, pandas, networkx.
"""
import argparse, hashlib, os, sys
import numpy as np, pandas as pd
import networkx as nx
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "afcp_out"); L = []


def say(s=""): print(s, flush=True); L.append(str(s))


def linked(D):
    """Art units that stay linked when any one examiner is removed, with everyone in them who has two or more grants."""
    while True:
        n = len(D); D = D[(D.groupby("x").y.transform("size") > 1) & (D.groupby("au").y.transform("size") > 1)]; c = D[["x", "au"]].drop_duplicates(); m = c[c.groupby("x").au.transform("size") > 1]
        g = nx.Graph(); g.add_edges_from(zip("x" + m.x.astype(str), "a" + m.au.astype(str))); n_of = D.groupby("au").size(); best = max(nx.biconnected_components(g), key=lambda k: sum(n_of.get(v, 0) for v in keep(k, D)))
        D = D[D.au.isin(keep(best, D))]
        if len(D) == n: return D


def keep(k, D):
    names = {"a" + str(v): v for v in D.au.unique()}; return {names[v] for v in k if v in names}


def twoway(D):
    """Plug-in and leave-one-out variances of examiner and art-unit effects, as shares of the variance of the outcome."""
    e, a = pd.factorize(D.x)[0], pd.factorize(D.au)[0]; y = D.y.values - D.y.mean(); N = len(y); E, A = e.max() + 1, a.max() + 1
    ne, na = np.bincount(e).astype(float), np.bincount(a).astype(float); C = np.zeros((E, A)); np.add.at(C, (e, a), 1); DC = C / ne[:, None]
    G = np.zeros((A, A)); G[1:, 1:] = np.linalg.inv((np.diag(na) - C.T @ DC)[1:, 1:]); ye, ya = np.bincount(e, y), np.bincount(a, y); psi = G @ (ya - DC.T @ ye); al = ye / ne - DC @ psi
    cell, ix = np.unique(e.astype("int64") * A + a, return_inverse=True); ce, ca = cell // A, cell % A; H = DC @ G; r = y - al[e] - psi[a]
    T = {k: np.zeros(len(cell)) for k in ("p", "e", "a", "c")}
    for s in range(0, len(cell), 500):
        i = np.arange(s, min(s + 500, len(cell))); za = G[:, ca[i]] - H[ce[i]].T; ze = -DC @ za; ze[ce[i], np.arange(len(i))] += 1 / ne[ce[i]]     # za, ze: columns of (X'X)^-1 x for each cell
        T["p"][i] = ze[ce[i], np.arange(len(i))] + za[ca[i], np.arange(len(i))]; me, ma = ne @ ze / N, na @ za / N
        T["e"][i] = ne @ ze ** 2 / N - me ** 2; T["a"][i] = na @ za ** 2 / N - ma ** 2; T["c"][i] = ((ne[:, None] * ze) * (DC @ za)).sum(0) / N - me * ma
    s2 = y * r / (1 - T["p"][ix]); V = y.var(); w = lambda v, n: (n @ v ** 2) / N - (n @ v / N) ** 2; cov = al[e] @ psi[a] / N - al[e].mean() * psi[a].mean()
    raw = np.array([w(al, ne), w(psi, na), cov]) / V; fix = raw - np.array([(T[k][ix] * s2).sum() for k in ("e", "a", "c")]) / V
    mv = pd.Series(ca).groupby(ce).size(); return dict(grants=N, examiners=E, art_units=A, movers=int((mv > 1).sum()), mean=D.y0.mean(), raw_examiner=raw[0], raw_art_unit=raw[1], raw_cov=raw[2], examiner=fix[0], art_unit=fix[1], cov=fix[2], sd_examiner=np.sqrt(max(fix[0], 0) * V))


def absorb(M, codes):
    M = M.copy()
    for _ in range(200):
        old = M.copy()
        for c in codes: n = np.bincount(c); M = M - np.stack([np.bincount(c, M[:, j]) / n for j in range(M.shape[1])], 1)[c]
        if abs(M - old).max() < 1e-9: break
    return M


def ols(D, xs):
    M = absorb(D[["y0"] + xs].values.astype(float), [pd.factorize(D.au)[0], pd.factorize(D.q)[0]]); X, y = M[:, 1:], M[:, 0]; B = np.linalg.inv(X.T @ X); b = B @ X.T @ y; u = (y - X @ b)[:, None] * X
    g = pd.factorize(D.x)[0]; S = np.stack([np.bincount(g, u[:, j]) for j in range(X.shape[1])], 1); k = g.max() + 1; return b, np.sqrt(np.diag(B @ (S.T @ S) @ B) * k / (k - 1))


def selftest():
    r = np.random.default_rng(3); E, A = 600, 30; al, ps = r.normal(0, .20, E), r.normal(0, .10, A); home = r.integers(0, A, E); two = r.random(E) < .4; e = np.repeat(np.arange(E), 8); a = np.where(two[e] & (r.random(len(e)) < .5), (home + r.integers(1, A, E))[e] % A, home[e]); got = []
    for s in range(100): y = al[e] + ps[a] + r.normal(0, .4, len(e)); D = linked(pd.DataFrame({"x": e, "au": a, "y": y, "y0": y})); t = twoway(D); V = D.y.var(ddof=0); got.append((t["raw_examiner"] * V, t["examiner"] * V, al[D.x].var(), t["art_unit"] * V, ps[D.au].var()))
    g = np.mean(got, 0); ok = abs(g[1] - g[2]) < .002 and g[0] - g[2] > .012 and abs(g[3] - g[4]) < .002      # corrected close to the truth, uncorrected not; 100 draws, se 0.0004
    q = pd.DataFrame({"x": ["a"] * 6, "q": [1999.0, 2005, 2005.25, 2005.5, 2005.75, 2006], "actions": [1, 3, 5, 9, 9, 9]}); ok &= start(q)["a"] == 2005
    print("SELF-TEST", "PASS" if ok else "FAIL", np.round(g, 4)); return bool(ok)


def start(q):
    q = q[q.actions >= 3].sort_values(["x", "q"]); k = (q.q * 4).round().astype(int); run = (k.groupby(q.x).shift(-3) - k) == 3; return q[run].groupby("x").q.first()


def main():
    p = argparse.ArgumentParser(); p.add_argument("--data"); p.add_argument("--selftest", action="store_true"); a = p.parse_args()
    if not selftest(): sys.exit("self-test failed; nothing written")
    if a.selftest: return
    E = pd.read_csv(os.path.join(a.data, "afcp_episodes.csv"), dtype={"app_num": str, "art_unit": str, "examiner_key": str}, parse_dates=["foa_date"]); E["disposition"] = E.disposition.fillna("none"); con = E.disposition == "considered"
    got = (len(E), int(con.sum()), int((con & (E.path == "rce")).sum()));
    if got != (2483372, 350504, 176173): sys.exit("GATE FAIL %s" % (got,))
    say("GATE PASS %s" % (got,)); au = E.art_unit.fillna(""); s = E.app_num.str[:2]; E = E[~(au.str.startswith("29") | au.isin(["1661", "1662"]) | s.isin(["29", "35"]))].copy(); E["year"] = (E.foa_date + pd.to_timedelta(E.days_foa_foar, unit="D")).dt.year
    say("\nA. LEDGER, utility applications: rounds %d" % len(E)); E["what"] = np.where(E.disposition != "none", E.disposition, np.where(E.episode_type == "afcp", "request, no decision", "no request")); T = pd.crosstab(E.path, E.what, margins=True); say(T.to_string()); say((T / T.loc["All"]).round(4).to_string())
    g = E[E.disposition == "considered"]; y = pd.crosstab(g.year, g.path); y["granted"] = y.sum(axis=1); y["rce_share"] = y.rce / y.granted; y["allowed_share"] = y.allowance / y.granted; say("\nGranted requests by year of the response"); say(y[y.granted > 100].round(4).to_string()); y.to_csv(os.path.join(OUT, "afcp24_ledger_year.csv"))
    G = g[g.path.isin(["allowance", "rce"]) & g.examiner_key.notna()].copy(); G["x"] = G.examiner_key.map({k: hashlib.sha1(("afcp" + k).encode()).hexdigest()[:12] for k in G.examiner_key.unique()}); G["au"] = G.art_unit; G["y0"] = (G.path == "allowance").astype(float)
    G["q"] = G.foa_date.dt.year + (G.foa_date.dt.quarter - 1) / 4; G["y"] = G.y0 - G.groupby("q").y0.transform("mean"); late = G.foa_date >= "2020-10-01"; ser = G.app_num.str[:2].astype(int).between(17, 19)
    say("\nB. EXAMINER OF RECORD AND ART UNIT, shares of the variance of the outcome"); R = []
    for nm, m in (("all", late | ~late), ("before October 2020", ~late), ("from October 2020", late), ("series before 17", ~ser), ("series 17 and later", ser)): R.append(dict(sample=nm, **twoway(linked(G[m])))); say("  " + "  ".join("%s %s" % (k, v if isinstance(v, (str, int, np.integer)) else "%.4f" % v) for k, v in R[-1].items()))
    pd.DataFrame(R).to_csv(os.path.join(OUT, "afcp24_twoway.csv"), index=False); G["net"] = G.y0 - G.groupby(["au", "q"]).y0.transform("mean")
    for mn in (10, 20, 50):
        c = G.groupby(["x", "au"]).net.agg(["mean", "size"]).reset_index(); c = c[c["size"] >= mn].sort_values(["x", "size", "au"], ascending=[True, False, True]); c["o"] = c.groupby("x").cumcount(); w = c[c.o < 2].pivot(index="x", columns="o", values="mean").dropna(); rr = w.corr().iloc[0, 1]; z = np.arctanh(rr); h = 1.96 / np.sqrt(len(w) - 3)
        say("  examiners with %d+ grants in each of two art units: %4d; correlation of the two rates, net of art unit by quarter: %.3f (%.3f to %.3f)" % (mn, len(w), rr, np.tanh(z - h), np.tanh(z + h)))
    say("\nC. TENURE AT THE FINAL REJECTION"); st = start(pd.read_csv(os.path.join(OUT, "afcp21_examiner.csv.gz"))); G["start"] = G.x.map(st); say("  grants with no start found %d; start after the action %d; start before 2004 %d of %d" % (G.start.isna().sum(), (G.start > G.q).sum(), (G.start < 2004).sum(), len(G)))
    G["t"] = G.q - G.start; H = G[G.t >= 0].copy(); H["new"] = H.start >= 2004; H["late"] = H.foa_date >= "2020-10-01"; H["bin"] = pd.cut(H.t, [-1, 1.99, 4.99, 9.99, 14.99, 99], labels=["under 2", "2 to 5", "5 to 10", "10 to 15", "15 or more"]); say(H.groupby(["new", "bin"], observed=True).y0.agg(["size", "mean"]).round(4).to_string()); R = []
    for nm, m in (("all", H.t >= 0), ("start 2004 or later", H.new), ("start 2004 or later, before October 2020", H.new & ~H.late), ("start 2004 or later, from October 2020", H.new & H.late), ("start before 2004", ~H.new)):
        b, se = ols(H[m], ["t"]); R.append((nm, int(m.sum()), b[0], se[0], b[0] / se[0])); say("  %-42s n %7d  per year of tenure %+.5f (%.5f)  t %.1f" % R[-1])
    H["q0"] = H.start; b, se = ols(H[H.new & (H.t < 15)].assign(early=lambda d: (d.t < 2).astype(float), mid=lambda d: ((d.t >= 2) & (d.t < 5)).astype(float)), ["early", "mid"]); say("  starters since 2004, against 5 to 15 years: under 2 years %+.4f (%.4f), 2 to 5 years %+.4f (%.4f)" % (b[0], se[0], b[1], se[1]))
    pd.DataFrame(R, columns=["sample", "n", "b", "se", "t"]).to_csv(os.path.join(OUT, "afcp24_tenure.csv"), index=False); ok = R[2][4] > 3 and R[3][4] > 3; say("  RULE: keep the gradient" if ok else "  RULE: drop the gradient"); open(os.path.join(OUT, "afcp24_summary.txt"), "w").write("\n".join(L) + "\n"); print("\nFINISHED")


if __name__ == "__main__": main()

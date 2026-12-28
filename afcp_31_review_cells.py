#!/usr/bin/env python3
"""
afcp_31_review_cells.py -- AFCP paper: counts from which Tables 3, 4, D1 and D2 and the examiner results can be rerun without application records.

BUILD   python afcp_31_review_cells.py --data <metering_out>     needs afcp_episodes.csv and afcp_out/afcp21_examiner.csv.gz
        afcp31_examiner_cells.csv.gz  examiner (random number) x art unit x quarter of the final rejection: considered requests ended by an allowance or RCE, and allowances;
                                      with the quarter in which the examiner's record starts. The numbers are drawn afresh and the key is not kept.
        afcp31_ledger.csv             utility rounds by year of the response, treatment of the request and ending
        afcp31_office.csv             responses of July 11, 2016 to January 12, 2017, all application types, by treatment and ending (Table D1)
        afcp31_first.csv              requests of May 19 to November 30, 2013, all application types, by ending and period in which the case ended (Table D2)
VERIFY  python afcp_31_review_cells.py     rebuilds the results from those four files and stops unless they equal the saved outputs of afcp_24, afcp_25 and afcp_26.
GATE    (build) 2,483,372 rounds, 350,504 considered, 176,173 considered and ended by an RCE.
Series 17 and earlier (a check in afcp_24, not in the paper) cannot be rerun here. ASCII. Needs numpy, pandas, networkx.
"""
import argparse, hashlib, os, re, sys
import numpy as np, pandas as pd
import afcp_24_examiners as X
R = X.OUT + os.sep; DATES = ["2013-09-30", "2013-11-30", "2014-01-31", "2014-06-30", "2026-06-14"]


def build(data):
    E = pd.read_csv(os.path.join(data, "afcp_episodes.csv"), dtype={"app_num": str, "art_unit": str, "examiner_key": str}, parse_dates=["foa_date"], low_memory=False); d = E.disposition.fillna("none")
    got = (len(E), int((d == "considered").sum()), int(((d == "considered") & (E.path == "rce")).sum()))
    if got != (2483372, 350504, 176173): sys.exit("GATE FAIL %s" % (got,))
    E["r"] = E.foa_date + pd.to_timedelta(E.days_foa_foar, unit="D"); E["what"] = np.where(d != "none", d, np.where(E.episode_type == "afcp", "request, no decision", "no request"))
    w = E[(E.r >= "2016-07-11") & (E.r <= "2017-01-12")]; w.groupby(["what", "path"]).size().rename("n").reset_index().to_csv(R + "afcp31_office.csv", index=False)
    q = E[(E.episode_type == "afcp") & (E.r >= "2013-05-19") & (E.r <= "2013-11-30")]; e = q.foa_date + pd.to_timedelta(q.days_to_terminal, unit="D")
    k = np.searchsorted(pd.to_datetime(DATES).values, e.values.astype("datetime64[ns]")); by = np.where(e.isna() | (k >= len(DATES)), "none by June 14, 2026", np.array(DATES + [""])[np.minimum(k, len(DATES))])
    q.assign(ended_by=by).groupby(["path", "ended_by"]).size().rename("n").reset_index().to_csv(R + "afcp31_first.csv", index=False)
    au, s = E.art_unit.fillna(""), E.app_num.str[:2]; E = E[~(au.str.startswith("29") | au.isin(["1661", "1662"]) | s.isin(["29", "35"]))].copy(); E["year"] = E.r.dt.year
    E.groupby(["year", "what", "path"]).size().rename("n").reset_index().to_csv(R + "afcp31_ledger.csv", index=False)
    G = E[(E.what == "considered") & E.path.isin(["allowance", "rce"]) & E.examiner_key.notna()].copy(); names = G.examiner_key.unique()
    h = pd.Series({k: hashlib.sha1(("afcp" + k).encode()).hexdigest()[:12] for k in names}); st = X.start(pd.read_csv(R + "afcp21_examiner.csv.gz")); start = h.map(st)
    num = pd.Series(np.random.default_rng().permutation(len(names)) + 1, index=names)          # seed from the operating system, not recorded
    G["examiner"] = G.examiner_key.map(num); G["record_start"] = G.examiner_key.map(start); G["quarter"] = G.foa_date.dt.year + (G.foa_date.dt.quarter - 1) / 4; G["allowed"] = (G.path == "allowance").astype(int)
    c = G.groupby(["examiner", "art_unit", "quarter", "record_start"], dropna=False).allowed.agg(["size", "sum"]).reset_index(); c.columns = ["examiner", "art_unit", "quarter", "record_start", "n", "allowed"]
    c.to_csv(R + "afcp31_examiner_cells.csv.gz", index=False); print("GATE PASS\nbuilt %d examiner cells, %d requests" % (len(c), c.n.sum()))


def verify():
    if not X.selftest(): sys.exit("self-test failed")
    bad = []; n = [0]; S24 = open(R + "afcp24_summary.txt").read()
    def same(name, a, b, tol=1e-9):
        a, b = np.asarray(a, float), np.asarray(b, float); ok = a.shape == b.shape and np.allclose(a, b, rtol=0, atol=tol); n[0] += 1; print("  %-66s %s" % (name, "same" if ok else "DIFFERENT")); bad.extend([] if ok else [name])
    L = pd.read_csv(R + "afcp31_ledger.csv").groupby(["path", "what"]).n.sum().unstack(); order = ["considered", "declined", "improper", "no request", "request, no decision"]; T = pd.DataFrame({k: L[k] for k in order}); T["All"] = T.sum(axis=1)
    block = S24.split("A. LEDGER")[1].split("All  ")[0]; old = [[int(v) for v in re.findall(r"\d+", re.search(r"(?m)^%s +(.*)$" % p, block).group(1))] for p in T.index]; print("\nTable 3, counts"); print(T.to_string()); same("Table 3: endings by treatment of the request", T, old)
    O = pd.read_csv(R + "afcp31_office.csv"); O["what"] = O.what.replace("no request", "response, no request"); O = O.pivot(index="what", columns="path", values="n").fillna(0); S25 = open(R + "afcp25_office_check.txt").read().split("Requests by year")[0]
    O.loc["all requests"] = O[O.index != "response, no request"].sum(); P = pd.concat([O.sum(axis=1), (O.div(O.sum(axis=1), axis=0) * 100).round(1)], axis=1); old = [[float(v) for v in re.search(r"(?m)^%s  +(.*)$" % k, S25).group(1).split()] for k in P.index]; same("Table D1: responses of July 2016 to January 2017", P, old)
    F = pd.read_csv(R + "afcp31_first.csv"); S26 = open(R + "afcp26_tests.txt").read()
    for d in DATES: k = F.ended_by <= d; new = [F[k & (F.path == "rce")].n.sum() / F.n.sum(), F[k].n.sum() / F.n.sum()]; o = re.search(d + r" RCE so far ([\d.]+), ended so far ([\d.]+)", S26); same("Table D2: %s, RCE %.3f, ended %.3f" % (d, *new), np.round(new, 3), [float(o[1]), float(o[2])], .00051)
    C = pd.read_csv(R + "afcp31_examiner_cells.csv.gz", dtype={"art_unit": str}); a = C[C.allowed > 0].assign(k=lambda t: t.allowed, y0=1.0); b = C[C.allowed < C.n].assign(k=lambda t: t.n - t.allowed, y0=0.0); G = pd.concat([a, b]); G = G.loc[G.index.repeat(G.k)] if G.index.is_unique else G.reset_index(drop=True).pipe(lambda t: t.loc[t.index.repeat(t.k)])
    G = G.rename(columns={"examiner": "x", "art_unit": "au", "quarter": "q"}).reset_index(drop=True); G["y"] = G.y0 - G.groupby("q").y0.transform("mean"); late = G.q >= 2020.75; W = pd.read_csv(R + "afcp24_twoway.csv").set_index("sample")
    for nm, m in (("all", late | ~late), ("before October 2020", ~late), ("from October 2020", late)): t = X.twoway(X.linked(G[m])); same("Table 4A: %s, examiner %.4f, art unit %.4f" % (nm, t["examiner"], t["art_unit"]), [t[k] for k in W.columns], W.loc[nm], 1e-7)
    G["net"] = G.y0 - G.groupby(["au", "q"]).y0.transform("mean")
    for mn in (10, 20):
        c = G.groupby(["x", "au"]).net.agg(["mean", "size"]).reset_index(); c = c[c["size"] >= mn].sort_values(["x", "size", "au"], ascending=[True, False, True]); c["o"] = c.groupby("x").cumcount(); w = c[c.o < 2].pivot(index="x", columns="o", values="mean").dropna(); r = w.corr().iloc[0, 1]
        o = re.search(r"with %d\+ grants in each of two art units: +(\d+); .*?: ([\d.]+) \(" % mn, S24); same("examiners with %d or more in two art units: %d, correlation %.3f" % (mn, len(w), r), [len(w), round(r, 3)], [int(o[1]), float(o[2])], .0011)
    G["t"] = G.q - G.record_start; H = G[G.t >= 0].copy(); H["new"] = H.record_start >= 2004; H["late"] = H.q >= 2020.75; z = H[H.new].groupby(pd.cut(H[H.new].t, [-1, 1.99, 4.99, 9.99, 14.99, 99])).y0.agg(["size", "mean"])
    o = re.findall(r"(?m)^(?:True)? +(?:under 2|2 to 5|5 to 10|10 to 15|15 or more) +(\d+) +([\d.]+)$", S24.split("True ")[1].join(["True ", ""])); same("Table 4B: allowance by experience, starters since 2004", z.round(4), [[int(i), float(j)] for i, j in o], .00011)
    V = pd.read_csv(R + "afcp24_tenure.csv").set_index("sample")
    for nm, m in (("all", H.t >= 0), ("start 2004 or later", H.new), ("start 2004 or later, before October 2020", H.new & ~H.late), ("start 2004 or later, from October 2020", H.new & H.late)): b, se = X.ols(H[m], ["t"]); same("tenure: %s, %.5f (%.5f)" % (nm, b[0], se[0]), [m.sum(), b[0], se[0]], V.loc[nm, ["n", "b", "se"]], 1e-7)
    if bad: sys.exit("VERIFY FAIL: %s" % bad)
    print("VERIFY PASS: %d comparisons, all the same" % n[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--data"); a = p.parse_args()
    if a.data: build(a.data)
    verify()

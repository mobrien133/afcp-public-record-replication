#!/usr/bin/env python3
"""
afcp_23_outcomes.py -- AFCP paper: outcomes on utility applications by applicant size, for the Research Policy plan. Runs on the PC.

LOCKED DESIGN (fixed 2026-12-26, before the full run)
  Unit      every final rejection, as in afcp_21 (whose reader and round rules are imported, not copied).
  Utility   art unit not 29xx (design) and not 1661 or 1662 (plant); application series not 29 or 35 (design).
  Size      large, or small (which includes micro), as recorded now, one value per application.
  Round     an ending is the first RCE, allowance or abandonment before the next final rejection.
  Any route the first allowance or abandonment after the final rejection, however many rounds later. This is the outcome for time to resolution.
  Use       art units in thirds by pilot requests per final rejection, July 2022 to December 2023, from afcp_out/afcp21_month.csv.gz (50 or more finals); 9 = none.
  Outputs   afcp23_month.csv.gz  month x art unit x earlier RCE x size (2010 on): counts, and days to resolution capped at 365 and at 730
            afcp23_daily.csv.gz  date x earlier RCE x size x use: final rejections, and responses, requests, RCEs and allowances by the date they happened
            afcp23_age.csv.gz    quarter of the final rejection x days since it x earlier RCE x size x use: the same events, for the expected number per day
GATE        before the utility rule, every shared column must equal afcp_out/afcp21_month.csv.gz exactly. Otherwise nothing is written.
RUN   python afcp_23_outcomes.py --selftest
      python afcp_23_outcomes.py --data "E:\\Storage\\Google Drive\\Dissertation\\metering_out"
Writes afcp_out/ in the repository. Reads only elsewhere. No application numbers or names are written. ASCII. Needs numpy and pandas.
"""
import argparse, glob, os, sys, time
import numpy as np, pandas as pd
import afcp_21_panel_checks as P
OUT, NONE, MUL = P.OUT, P.NONE, P.MUL
SHARED = ["n", "resp90", "req90", "resp182", "req182", "considered", "declined", "rce90", "all90", "aba90", "rce182", "all182", "aba182", "rce365", "all365", "aba365", "anyrce365"]
KEY = ["later", "small", "g"]


def read(f):
    o = []; use = P.USE + ["entity"]
    for c in pd.read_csv(f, header=None, names=P.COLS, usecols=use, dtype=str, chunksize=1000000): o.append(c[(c.is_mail == "0") & c.action_type.isin(P.KEEP)])
    e = pd.concat(o, ignore_index=True); d = pd.to_datetime(e.event_date.str[:10], errors="coerce"); e = e[d.notna()].copy()
    e["d"] = (d[d.notna()] - pd.Timestamp("1970-01-01")).dt.days.astype("int64"); return e[(e.d > 0) & (e.d < MUL)]


def build(e, use):
    r, K, apps = P.rounds(e); far = np.full(len(r), MUL - 1); a, d = r.a.values, r.d.values
    r["alw"] = P.first(K["allowance"], a, d, far, strict=False); r["res"] = np.minimum(r.alw, P.first(K["abandonment"], a, d, far, strict=False))
    one = e.drop_duplicates("app_num").set_index("app_num"); r["small"] = (one.entity.reindex(apps).values[a] == "small").astype(int); s = apps.str[:2].values[a]
    r["g"] = r.au.map(use).fillna(9).astype(int); r["utility"] = ~(r.au.str.startswith("29") | r.au.isin(["1661", "1662"]) | np.isin(s, ["29", "35"])); return r[r.d >= 14610]


def cells(r):
    x = pd.DataFrame({"month": r.d.values.astype("datetime64[D]").astype("datetime64[M]").astype(str), "au": r.au.values, "later": r.later.values, "small": r.small.values, "n": 1}); d = r.d.values
    for h in (90, 182): x["resp%d" % h] = (r.resp.values - d <= h).astype(int); x["req%d" % h] = (r.req.values - d <= h).astype(int)
    x["considered"] = (r.con.values < NONE).astype(int); x["declined"] = (r.dec.values < NONE).astype(int)
    for h in (90, 182, 365):
        for p in ("rce", "allowance", "abandonment"): x["%s%d" % (p[:3], h)] = ((r.path.values == p) & (r.end.values - d <= h)).astype(int)
    x["anyrce365"] = (r.wait.values - d <= 365).astype(int)
    for h in (182, 365, 730): x["anyall%d" % h] = (r.alw.values - d <= h).astype(int); x["resolved%d" % h] = (r.res.values - d <= h).astype(int)
    for h in (365, 730): x["days%d" % h] = np.minimum(r.res.values - d, h)
    return x.groupby(["month", "au", "later", "small"]).sum()


def dated(r):
    """Events by date and by days since the final rejection, first 182 days."""
    day, age = [r.groupby(["d"] + KEY).size().rename("finals")], []; q = r.d.values.astype("datetime64[D]").astype("datetime64[M]").astype("int64") // 3
    for c, k in (("resp", None), ("req", None), ("end", "rce"), ("end", "allowance")):
        w = (r[c] - r.d <= 182) & ((r.path == k) if k else True); x = r[w]; nm = k or c; day.append(x.groupby([c] + KEY).size().rename(nm).rename_axis(["d"] + KEY))
        age.append(x.assign(q=q[w.values], age=(x[c] - x.d)).groupby(["q", "age"] + KEY).size().rename(nm))
    return pd.concat(day, axis=1).fillna(0).astype("int64"), pd.concat(age, axis=1).fillna(0).astype("int64")


def thirds(m):
    m = m[~m.au.str.startswith("29") & m.month.between("2022-07", "2023-12")].groupby("au")[["n", "req182"]].sum(); m = m[m.n >= 50]; m["u"] = m.req182 / m.n; m = m.sort_values(["u"], kind="stable")
    return pd.Series(np.minimum((m.n.cumsum() / m.n.sum() * 3).astype(int).values, 2), index=m.index)


def selftest():
    if not P.selftest(): return False
    rows = [("12000001", "final", "CTFR", "2015-01-05", "small", "2101"), ("12000001", "after_final_response", "A.NE", "2015-02-04", "small", "2101"), ("12000001", "rce", "RCEX", "2015-04-05", "small", "2101"), ("12000001", "final", "CTFR", "2015-10-01", "small", "2101"), ("12000001", "allowance", "NOA", "2015-12-01", "small", "2101"),
            ("29000001", "final", "CTFR", "2015-01-05", "large", "2101"), ("12000002", "final", "CTFR", "2015-01-05", "large", "2911"), ("12000003", "final", "CTFR", "2015-01-05", "large", "2101"), ("12000003", "abandonment", "ABN", "2017-01-04", "large", "2101")]
    e = pd.DataFrame(rows, columns=["app_num", "action_type", "event_code", "x", "entity", "art_unit"]); e["d"] = pd.to_datetime(e.x).values.astype("datetime64[D]").astype("int64")
    r = build(e, {"2101": 2}); u = r[r.utility]; c = cells(u).reset_index(); z = c[c.small == 1]; y = c[c.small == 0]; dd, aa = dated(u)
    ok = r.utility.sum() == 3 and (r.g == 2).sum() == 4 and list(z.sort_values("month").anyall365) == [1, 1] and list(z.sort_values("month").days365) == [330, 61] and list(y.resolved730) == [1] and list(y.resolved365) == [0] and list(y.days730) == [730] and dd.resp.sum() == 1 and dd.finals.sum() == 3 and int(aa.reset_index().query("resp==1").age.iloc[0]) == 30
    print("SELF-TEST 23", "PASS" if ok else "FAIL"); return bool(ok)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--data"); p.add_argument("--selftest", action="store_true"); p.add_argument("--partial", action="store_true", help="test on some of the files; no gate, nothing kept"); a = p.parse_args()
    if not selftest(): sys.exit("self-test failed; nothing written")
    if a.selftest: return
    old = pd.read_csv(os.path.join(OUT, "afcp21_month.csv.gz"), dtype={"au": str}); old["au"] = old.au.fillna(""); use = thirds(old); fs = sorted(glob.glob(os.path.join(a.data, "oa_events_panel.part_*.csv"))); t = time.time()
    if len(fs) != 27 and not a.partial: sys.exit("expected 27 event files, found %d" % len(fs))
    A, M, D, G = [], [], [], []
    for i, f in enumerate(fs, 1):
        r = build(read(f), use); A.append(cells(r).groupby(level=[0, 1, 2]).sum()[SHARED]); u = r[r.utility]; M.append(cells(u)); x, y = dated(u); D.append(x); G.append(y); print("  %2d of %d  finals from 2010 %8d, utility %8d  %.1f min" % (i, len(fs), len(r), len(u), (time.time() - t) / 60), flush=True)
    A = pd.concat(A).groupby(level=[0, 1, 2]).sum(); o = old.set_index(["month", "au", "later"])[SHARED].sort_index(); m = pd.concat(M).groupby(level=[0, 1, 2, 3]).sum(); y = m.groupby(m.index.get_level_values(0).str[:4]).sum()
    S = pd.DataFrame({"finals": y.n, "response182": y.resp182 / y.n, "rce365": y.rce365 / y.n, "allowance365": y.all365 / y.n, "any_allowance365": y.anyall365 / y.n, "resolved365": y.resolved365 / y.n, "mean_days365": y.days365 / y.n, "resolved730": y.resolved730 / y.n})
    if a.partial: print(S.round(4).to_string()); print("PARTIAL TEST ONLY; nothing written"); return
    if not (A.sort_index().index.equals(o.index) and (A.sort_index().values == o.values).all()): sys.exit("GATE FAIL: the shared columns differ from afcp_21. Nothing written.")
    L = ["AFCP 23: outcomes on utility applications", "GATE PASS: %d cells and %d columns equal afcp_21" % o.shape, "finals %d, utility %d" % (o.n.sum(), m.n.sum()), "", S.round(4).to_string()]
    m.reset_index().to_csv(os.path.join(OUT, "afcp23_month.csv.gz"), index=False); z = pd.concat(D).groupby(level=[0, 1, 2, 3]).sum().reset_index(); z["d"] = z.d.values.astype("datetime64[D]").astype(str); z.to_csv(os.path.join(OUT, "afcp23_daily.csv.gz"), index=False)
    z = pd.concat(G).groupby(level=[0, 1, 2, 3, 4]).sum().reset_index(); z["q"] = 1970 + z.q // 4 + (z.q % 4) / 4; z.to_csv(os.path.join(OUT, "afcp23_age.csv.gz"), index=False); open(os.path.join(OUT, "afcp23_summary.txt"), "w").write("\n".join(L) + "\n"); print("\n".join(L)); print("\nFINISHED: " + OUT)


if __name__ == "__main__": main()

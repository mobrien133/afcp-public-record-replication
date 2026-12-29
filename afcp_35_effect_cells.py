#!/usr/bin/env python3
"""
afcp_35_effect_cells.py -- AFCP effectiveness test, step 1 of 2: follow every final rejection to its state one, two and three years later. Runs on the PC.

LOCKED DESIGN (fixed 2026-12-27, before any of these outcomes was computed). The tests and decision rules are in afcp_36_effect_tests.py.
  Unit      final rejections of utility applications from January 2012, as in afcp_23 (readers and round rules of afcp_21 are imported).
  Kind      0 response, no request; 1 request considered; 2 request declined; 3 request improper; 4 request, no decision recorded; 5 no response in the round.
            If two decisions are recorded the first one counts.
  Clock     two clocks: from the response (kinds 0 to 4) and from the final rejection (all kinds, prefix f).
  State     at day H the application is closed if its last event so far is an allowance or an abandonment, and open if it is an RCE, a rejection or nothing.
            Allowed and abandoned are kept apart. An allowance followed by an RCE or a rejection inside H is open. Same day: closed wins, allowance before abandonment.
  Work      office actions (rejections) and RCEs in the 730 days after the response; interview or advisory action within 90 days of the response and inside the round.
  Period    year x part: 1 Jan-Mar, 2 Apr-May, 3 Jun, 4 Jul-Sep, 5 Oct 1-Dec 14, 6 Dec 15-31 (date of the final rejection).
GATE        rejections, considered and declined by month and art unit must equal afcp_out/afcp23_month.csv.gz exactly from 2012. Otherwise nothing is written.
OUTPUT      afcp_out/afcp35_cells.csv.gz: counts by examiner (random number, key not kept) x art unit x period x kind x earlier RCE x applicant size.
RUN   python afcp_35_effect_cells.py --selftest
      python afcp_35_effect_cells.py --data "E:\\Storage\\Google Drive\\Dissertation\\metering_out"
      python afcp_35_effect_cells.py --recode --data ...   CORRECTION added 2026-12-27, after the results of afcp_36 were known. Some codes typed as endings undo one:
      NRAB, WABN, WPABN, ODPD17, M327-C (abandonment rescinded or withdrawn) and W/N= (allowance withdrawn). With --recode the state one, two and three years later
      reads them as reopening the application, and leaves out A.NA, an applicant's paper. Rounds, kinds and the gate are unchanged. Writes afcp35r_cells.csv.gz beside the first file.
No application numbers or names are written. ASCII. Needs numpy and pandas.
"""
import argparse, glob, os, sys, time
import numpy as np, pandas as pd
import afcp_21_panel_checks as P, afcp_23_outcomes as Q
OUT, NONE, MUL = P.OUT, P.NONE, P.MUL; EXTRA = [t for t in ("afcp_improper", "interview", "advisory") if t not in P.KEEP]; P.KEEP = list(P.KEEP) + EXTRA
START = int(np.datetime64("2012-01-01").astype(int)); KEYS = ["x", "au", "period", "kind", "later", "small"]; H = (365, 730, 1095)
UNDO = ["NRAB", "WABN", "WPABN", "ODPD17", "M327-C", "W/N="]; RECODE = [False]


def read(f):
    o = []; use = list(dict.fromkeys(P.USE + ["entity", "examiner_key"]))
    for c in pd.read_csv(f, header=None, names=P.COLS, usecols=use, dtype=str, chunksize=1000000): o.append(c[(c.is_mail == "0") & c.action_type.isin(P.KEEP)])
    e = pd.concat(o, ignore_index=True); d = pd.to_datetime(e.event_date.str[:10], errors="coerce"); e = e[d.notna()].copy()
    e["d"] = (d[d.notna()] - pd.Timestamp("1970-01-01")).dt.days.astype("int64"); return e[(e.d > 0) & (e.d < MUL)]


def last(keys, a, lo, hi):
    """Last event day in (lo, hi] of application a, or -1."""
    if not len(keys): return np.full(len(a), -1, dtype="int64")
    i = np.searchsorted(keys, a * MUL + hi, side="right") - 1; v = keys[np.maximum(i, 0)]; ok = (i >= 0) & (v > a * MUL + lo); return np.where(ok, v % MUL, -1)


def count(keys, a, lo, hi): return np.searchsorted(keys, a * MUL + hi, side="right") - np.searchsorted(keys, a * MUL + lo, side="right")


def state(K, a, d, t0, h):
    """1 allowed, 2 abandoned, 0 open at t0 + h, from events after the final rejection on day d."""
    hi = np.minimum(t0 + h, MUL - 1); w = last(K["allowance"], a, d - 1, hi); b = last(K["abandonment"], a, d - 1, hi)          # d - 1: an ending on the day of the rejection counts, as in afcp_21
    op = np.maximum.reduce([last(K[t], a, d, hi) for t in ("rce", "non_final", "final", "undo") if t in K]); c = np.maximum(w, b); return np.where((c < 0) | (c < op), 0, np.where(w >= b, 1, 2))


def build(e):
    r, K, apps = P.rounds(e); one = e.drop_duplicates("app_num").set_index("app_num"); a = r.a.values.astype("int64"); d = r.d.values
    r["small"] = (one.entity.reindex(apps).values[a] == "small").astype(int); r["x"] = one.examiner_key.reindex(apps).fillna("").values[a]; s = apps.str[:2].values[a]
    keep = ~(r.au.str.startswith("29") | r.au.isin(["1661", "1662"]) | np.isin(s, ["29", "35"])).values & (d >= START); r = r[keep].reset_index(drop=True); a = r.a.values.astype("int64"); d = r.d.values
    far = np.minimum(P.first(K["final"], a, d, np.full(len(a), MUL - 1)), MUL - 1); stop = np.minimum(r.end.values, far); imp = P.first(K["afcp_improper"], a, d, stop, strict=False); con, dec = r.con.values, r.dec.values; low = np.minimum.reduce([con, dec, imp])
    if RECODE[0]:
        u = e.event_code.isin(UNDO); v = e.assign(k=apps.get_indexer(e.app_num).astype("int64") * MUL + e.d.values)
        K = dict(K, undo=np.unique(v.k[u].values), allowance=np.unique(v.k[(v.action_type == "allowance") & ~u & (v.event_code != "A.NA")].values), abandonment=np.unique(v.k[(v.action_type == "abandonment") & ~u].values))
    has = r.resp.values < NONE; r["kind"] = np.select([(low < NONE) & (con == low), (low < NONE) & (dec == low), low < NONE, r.req.values < NONE, has], [1, 2, 3, 4, 0], 5)
    t0 = np.where(has, r.resp.values, np.where(low < NONE, low, d)); c = pd.DataFrame({"x": r.x, "au": r.au, "kind": r.kind, "later": r.later, "small": r.small, "n": 1})
    dt = pd.DatetimeIndex(d.astype("datetime64[D]")); m, dy = dt.month.values, dt.day.values; c["period"] = dt.year.values * 10 + np.select([m <= 3, m <= 5, m == 6, m <= 9, (m < 12) | (dy <= 14)], [1, 2, 3, 4, 5], 6)
    for h in H: z = state(K, a, d, t0, h); c["alw%d" % h] = (z == 1).astype(int); c["aba%d" % h] = (z == 2).astype(int)
    for h in (365, 730): z = state(K, a, d, d, h); c["falw%d" % h] = (z == 1).astype(int); c["faba%d" % h] = (z == 2).astype(int)
    c["acts"] = count(K["non_final"], a, t0, t0 + 730) + count(K["final"], a, t0, t0 + 730); c["rces"] = count(K["rce"], a, t0 - 1, t0 + 730); lim = np.minimum(t0 + 90, stop)
    c["itw"] = (P.first(K["interview"], a, t0, lim, strict=False) < NONE).astype(int); c["adv"] = (P.first(K["advisory"], a, t0, lim, strict=False) < NONE).astype(int)
    g = pd.DataFrame({"month": dt.values.astype("datetime64[M]").astype(str), "au": r.au, "n": 1, "considered": (con < NONE).astype(int), "declined": (dec < NONE).astype(int)}).groupby(["month", "au"]).sum()
    return c.groupby(KEYS).sum(), g


def selftest():
    if not P.selftest(): return False
    R = [("12000001", "final", "CTFR", "2015-01-05"), ("12000001", "afcp_request", "RAFC", "2015-03-01"), ("12000001", "afcp_considered", "AFAC", "2015-03-10"), ("12000001", "interview", "EXIN", "2015-03-08"), ("12000001", "allowance", "NOA", "2015-04-01"),
         ("12000002", "final", "CTFR", "2015-01-05"), ("12000002", "afcp_request", "RAFC", "2015-03-01"), ("12000002", "afcp_declined", "AFNE", "2015-03-10"), ("12000002", "advisory", "CTAV", "2015-03-10"), ("12000002", "rce", "RCEX", "2015-04-01"), ("12000002", "non_final", "CTNF", "2015-08-01"), ("12000002", "allowance", "NOA", "2016-06-01"),
         ("12000003", "final", "CTFR", "2015-01-05"), ("12000003", "after_final_response", "A.NE", "2015-03-01"), ("12000003", "allowance", "NOA", "2015-04-01"), ("12000003", "rce", "RCEX", "2015-05-01"), ("12000003", "abandonment", "ABN", "2017-02-01"), ("12000004", "final", "CTFR", "2015-01-05"), ("12000004", "abandonment", "ABN", "2015-08-01")]
    e = pd.DataFrame(R, columns=["app_num", "action_type", "event_code", "z"]); e["d"] = pd.to_datetime(e.z).values.astype("datetime64[D]").astype("int64"); e["art_unit"] = "2101"; e["entity"] = "large"; e["examiner_key"] = "X"; c, g = build(e); c = c.reset_index().set_index("kind")
    want = {1: dict(alw365=1, alw730=1, acts=0, rces=0, itw=1, adv=0), 2: dict(alw365=0, aba365=0, alw730=1, acts=1, rces=1, itw=0, adv=1), 0: dict(alw365=0, alw730=0, aba730=1, rces=1), 5: dict(aba365=1, falw365=0, faba365=1)}
    bad = [(k, v, int(c.loc[k, v])) for k, w in want.items() for v, z in w.items() if c.loc[k, v] != z]; ok = not bad and (c.period == 20151).all() and int(g.considered.sum()) == 1
    R = [("12000005", "final", "CTFR", "2015-01-05"), ("12000005", "abandonment", "ABN2", "2015-07-10"), ("12000005", "abandonment", "NRAB", "2015-08-01"), ("12000006", "final", "CTFR", "2015-01-05"), ("12000006", "allowance", "N/=.", "2015-07-10"), ("12000006", "allowance", "W/N=", "2015-08-01"), ("12000006", "allowance", "N/=.", "2016-06-01")]
    e = pd.DataFrame(R, columns=["app_num", "action_type", "event_code", "z"]); e["d"] = pd.to_datetime(e.z).values.astype("datetime64[D]").astype("int64"); e["art_unit"] = "2101"; e["entity"] = "large"; e["examiner_key"] = "X"
    old = build(e)[0][["alw365", "aba365", "alw730"]].sum().tolist(); RECODE[0] = True; new = build(e)[0][["alw365", "aba365", "alw730"]].sum().tolist(); RECODE[0] = False; ok = ok and old == [1, 1, 1] and new == [0, 0, 1]; bad = bad or [old, new]; print("SELF-TEST 35", "PASS" if ok else "FAIL %s" % bad); return ok


def main():
    p = argparse.ArgumentParser(); p.add_argument("--data"); p.add_argument("--selftest", action="store_true"); p.add_argument("--recode", action="store_true"); p.add_argument("--partial", action="store_true", help="test on some of the files; prints sizes only, writes nothing"); a = p.parse_args()
    if not selftest(): sys.exit("self-test failed; nothing written")
    if a.selftest: return
    RECODE[0] = a.recode
    fs = sorted(f for f in glob.glob(os.path.join(a.data, "oa_events_panel.part_*.csv")) if os.path.getsize(f) > 0); t = time.time(); print("event files: %d" % len(fs)); C, G = [], []
    if len(fs) != 27 and not a.partial: sys.exit("expected 27 event files")
    for i, f in enumerate(fs, 1): c, g = build(read(f)); C.append(c); G.append(g); print("  %2d of %d  rejections %8d  cells %8d  %.1f min" % (i, len(fs), c.n.sum(), len(c), (time.time() - t) / 60), flush=True)
    c = pd.concat(C).groupby(level=KEYS).sum().reset_index(); g = pd.concat(G).groupby(level=[0, 1]).sum(); w = pd.read_csv(os.path.join(OUT, "afcp23_month.csv.gz"), dtype={"au": str}); w = w[w.month >= "2012-01"].assign(au=lambda v: v.au.fillna("")).groupby(["month", "au"])[["n", "considered", "declined"]].sum()
    if a.partial: print("cells %d, of which kinds:\n%s\nPARTIAL TEST ONLY; nothing written" % (len(c), c.groupby("kind").n.sum().to_string())); k = g.join(w, rsuffix="_all"); print("months and art units above the full count: %d" % (k.n > k.n_all).sum()); return
    j = w.join(g, how="outer", rsuffix="_new").fillna(0); bad = sum(int((j[v] != j[v + "_new"]).sum()) for v in ("n", "considered", "declined")); print("gate: %d cells, %d differences; rejections %d, considered %d, declined %d" % (len(j), bad, g.n.sum(), g.considered.sum(), g.declined.sum()))
    if bad: sys.exit("GATE FAIL. Nothing written.")
    nm = c.x.unique(); nm = nm[nm != ""]; num = pd.Series(np.random.default_rng().permutation(len(nm)) + 1, index=nm); c["x"] = c.x.map(num).fillna(0).astype(int); c = c.sort_values(KEYS); o = os.path.join(OUT, "afcp35r_cells.csv.gz" if a.recode else "afcp35_cells.csv.gz"); c.to_csv(o, index=False, compression={"method": "gzip", "compresslevel": 9})
    print("GATE PASS\nwrote %d cells, %d examiners, %.1f MB\nFINISHED: %s" % (len(c), len(num), os.path.getsize(o) / 1e6, o))


if __name__ == "__main__": main()

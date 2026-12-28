#!/usr/bin/env python3
"""
afcp_21_panel_checks.py -- AFCP paper: one pass over the 27 event files (filing years 2001 to 2026 and one with no filing date; about 10 GB). Runs on the PC.

LOCKED DESIGN (fixed 2026-12-26, before the full files were read; filing years 2010 and 2023 were used to test the code)
  Unit     every final rejection (CTFR, is_mail 0), whether or not the applicant responded. afcp_episodes.csv keeps only rounds with
           an after-final response, and the pilot changed how often applicants respond, so it cannot be the denominator.
  Round    runs to the first RCE, allowance or abandonment that comes before the next final rejection. A non-final rejection is recorded.
  Outputs  afcp21_link.csv      for each filing year, rounds in afcp_episodes.csv ended by an RCE, and how many have an office action between
           afcp21_month.csv.gz  month x art unit x earlier RCE: finals, responses, requests, decisions, endings by 90, 182 and 365 days
           afcp21_daily.csv     responses, requests, RCEs and allowances by filing date and earlier RCE, from finals in the previous 182 days
           afcp21_examiner.csv.gz  hashed examiner x quarter: office actions on cases now assigned to that name (for a tenure start that one inherited case cannot set)
  Limit    the source has one examiner and one art unit per application, the latest ones. No output can undo that.
GATE     (all files) CTFR 4,964,420; RCEX 3,094,509; RAFC 710,768; AFAC 362,400; AFNE 223,911; RCE-ended rounds matched 1,224,300, considered 176,173.
         Finals per month, July 2022 to December 2024, art units 29xx left out, within 1 percent of tp_out/t8/tp08_month.csv.
         If a gate fails the outputs are deleted and the script stops with an error.
RUN   python afcp_21_panel_checks.py --selftest
      python afcp_21_panel_checks.py --data "E:\\Storage\\Google Drive\\Dissertation\\metering_out"
Writes afcp_out/ in the repository. Reads only elsewhere. No application numbers or names are written. ASCII. Needs numpy and pandas.
"""
import argparse, glob, hashlib, os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "afcp_out")
COLS = "app_num source_year filing_date art_unit examiner_key examiner_res entity software ai cpc status fitf event_date event_code event_desc action_type is_mail".split()
USE = ["app_num", "art_unit", "examiner_key", "event_date", "event_code", "action_type", "is_mail"]
KNOWN = {"CTFR": 4964420, "RCEX": 3094509, "RAFC": 710768, "AFAC": 362400, "AFNE": 223911}
KEEP = ["final", "non_final", "after_final_response", "afcp_request", "afcp_considered", "afcp_declined", "rce", "allowance", "abandonment"]
MUL, NONE = 100000, 10 ** 8


def first(keys, app, lo, hi, strict=True):
    """First event day in (lo, hi], or [lo, hi] when not strict, for each query; NONE if there is none."""
    i = np.searchsorted(keys, app * MUL + lo, side="right" if strict else "left"); r = np.full(len(app), NONE, dtype="int64")
    ok = i < len(keys); v = keys[i[ok]]; good = v <= app[ok] * MUL + np.minimum(hi[ok], MUL - 1); w = np.where(ok)[0][good]; r[w] = v[good] % MUL; return r


def read(f):
    out = []
    for c in pd.read_csv(f, header=None, names=COLS, usecols=USE, dtype=str, chunksize=1000000):
        out.append(c[(c.is_mail == "0") & c.action_type.isin(KEEP)])
    e = pd.concat(out, ignore_index=True); n = e.event_code.value_counts(); d = pd.to_datetime(e.event_date.str[:10], errors="coerce"); e = e[d.notna()].copy()
    e["d"] = (d[d.notna()] - pd.Timestamp("1970-01-01")).dt.days.astype("int64"); return e[(e.d > 0) & (e.d < MUL)], n       # counts are taken before undated and pre-1970 rows go


def rounds(e):
    """One row per final rejection, with days to each later event inside the round."""
    apps = pd.Index(e.app_num.unique()); e = e.assign(a=apps.get_indexer(e.app_num).astype("int64")); K = {}
    for t in KEEP:
        x = e[e.action_type == t]; x = x[x.event_code == "CTFR"] if t == "final" else x; x = x[x.event_code == "RCEX"] if t == "rce" else x
        K[t] = np.unique(x.a.values * MUL + x.d.values)
    au = e.drop_duplicates("a").set_index("a").art_unit.fillna(""); a, d = K["final"] // MUL, K["final"] % MUL; far = np.full(len(a), MUL - 1)
    nf = first(K["final"], a, d, far); hi = np.minimum(nf, MUL - 1)
    r = pd.DataFrame({"a": a, "d": d, "au": au.reindex(a).values})
    ends = {t: first(K[t], a, d, hi, strict=False) for t in ("rce", "allowance", "abandonment")}; end = np.minimum.reduce(list(ends.values())); r["end"] = end
    r["path"] = np.select([end == NONE] + [ends[t] == end for t in ("rce", "allowance")], ["none", "rce", "allowance"], "abandonment")
    stop = np.minimum(end, hi)
    for t, c in (("after_final_response", "resp"), ("afcp_request", "req"), ("afcp_considered", "con"), ("afcp_declined", "dec")): r[c] = first(K[t], a, d, stop, strict=False)
    r["resp"] = np.minimum(r.resp, r.req); cum = K["rce"]; r["later"] = (np.searchsorted(cum, a * MUL + d, side="left") > np.searchsorted(cum, a * MUL, side="left")).astype(int)
    r["wait"] = first(K["rce"], a, d, far); return r, K, apps


def month(r):
    x = pd.DataFrame({"month": r.d.values.astype("datetime64[D]").astype("datetime64[M]").astype(str), "au": r.au, "later": r.later, "n": 1})
    for h in (90, 182): x["resp%d" % h] = (r.resp - r.d <= h).astype(int); x["req%d" % h] = (r.req - r.d <= h).astype(int)
    x["considered"] = (r.con < NONE).astype(int); x["declined"] = (r.dec < NONE).astype(int)
    for h in (90, 182, 365):
        for p in ("rce", "allowance", "abandonment"): x["%s%d" % (p[:3], h)] = ((r.path == p) & (r.end - r.d <= h)).astype(int)
    x["anyrce365"] = (r.wait - r.d <= 365).astype(int); return x.groupby(["month", "au", "later"]).sum()


def daily(r):
    o = []
    for c, k in (("resp", None), ("req", None), ("end", "rce"), ("end", "allowance")):
        m = (r[c] - r.d <= 182) & (~r.au.str.startswith("29")); m &= True if k is None else r.path == k
        o.append(r[m].groupby([c, "later"]).size().rename(k or c).rename_axis(["d", "later"]))
    f = r[~r.au.str.startswith("29")].groupby(["d", "later"]).size().rename("finals"); return pd.concat([f] + o, axis=1).fillna(0).astype("int64")


def link(ep, K, apps):
    i = apps.get_indexer(ep.app_num); g = ep[i >= 0]; a = i[i >= 0].astype("int64"); lo, hi = g.f.values + g.days_foa_foar.values, g.f.values + g.days_to_terminal.values - 1
    hit = (first(K["non_final"], a, lo, hi) < NONE) | (first(K["final"], a, lo, hi) < NONE); dated = first(K["rce"], a, hi + 1, hi + 1, strict=False) < NONE; c = g.disposition.values == "considered"
    return {"rce_rounds": len(g), "action_between": int(hit.sum()), "ending_is_dated_rce": int(dated.sum()), "considered": int(c.sum()), "considered_action_between": int((hit & c).sum())}


def selftest():
    D = lambda s: str(np.datetime64(s)); rows = [("A", "final", "CTFR", "2015-01-05"), ("A", "afcp_request", "RAFC", "2015-03-01"), ("A", "afcp_considered", "AFAC", "2015-03-10"), ("A", "rce", "RCEX", "2015-04-01"), ("A", "final", "CTFR", "2015-10-01"), ("A", "allowance", "NOA", "2015-11-01"),
        ("B", "final", "CTFR", "2015-01-05"), ("B", "after_final_response", "A.NE", "2015-02-01"), ("B", "non_final", "CTNF", "2015-03-01"), ("B", "rce", "RCEX", "2015-05-01"), ("C", "final", "CTFR", "2015-01-05"), ("C", "final", "CTFR", "2015-06-01"), ("C", "rce", "RCEX", "2015-06-01")]
    e = pd.DataFrame(rows, columns=["app_num", "action_type", "event_code", "x"]); e["d"] = pd.to_datetime(e.x).values.astype("datetime64[D]").astype("int64"); e["art_unit"] = "2101"; r, K, ap = rounds(e)
    got = list(zip(ap[r.a], r.path, r.later, (r.resp < NONE).astype(int), (r.con < NONE).astype(int), np.where(r.end < NONE, r.end - r.d, -1)))
    want = [("A", "rce", 0, 1, 1, 86), ("A", "allowance", 1, 0, 0, 31), ("B", "rce", 0, 1, 0, 116), ("C", "rce", 0, 0, 0, 147), ("C", "rce", 0, 0, 0, 0)]
    f = np.datetime64("2015-01-05").astype(int); ep = pd.DataFrame({"app_num": ["A", "B"], "f": [f, f], "days_foa_foar": [55, 27], "days_to_terminal": [86, 116], "disposition": ["considered", "none"]}); k = link(ep, K, ap)
    ok = [tuple(map(str, g)) for g in got] == [tuple(map(str, w)) for w in want] and k["action_between"] == 1 and k["ending_is_dated_rce"] == 2 and k["considered_action_between"] == 0
    print("SELF-TEST", "PASS" if ok else "FAIL %s %s" % (got, k)); return ok


def main():
    p = argparse.ArgumentParser(); p.add_argument("--data"); p.add_argument("--selftest", action="store_true"); p.add_argument("--partial", action="store_true", help="test on some of the files: totals are not gated and nothing is kept"); a = p.parse_args()
    if not selftest(): sys.exit("self-test failed; nothing written")
    if a.selftest: return
    fs = sorted(f for f in glob.glob(os.path.join(a.data, "oa_events_panel.part_*.csv")) if os.path.getsize(f) > 0); t = time.time(); print("event files: %d" % len(fs))
    if len(fs) != 27 and not a.partial: sys.exit("expected 27 event files: filing years 2001 to 2026 and one without a filing date")
    ep = pd.read_csv(os.path.join(a.data, "afcp_episodes.csv"), usecols=["app_num", "foa_date", "disposition", "path", "days_foa_foar", "days_to_terminal"], dtype={"app_num": str}); ep = ep[ep.path == "rce"].copy(); ep["disposition"] = ep.disposition.fillna("none"); ep["f"] = pd.to_datetime(ep.foa_date).values.astype("datetime64[D]").astype("int64")
    ep["days_foa_foar"] = ep.days_foa_foar.astype("int64"); ep["days_to_terminal"] = ep.days_to_terminal.astype("int64"); C = dict.fromkeys(KNOWN, 0); S, M, Y, X = [], [], [], []
    for i, f in enumerate(fs, 1):
        e, vc = read(f)
        for k in C: C[k] += int(vc.get(k, 0))
        r, K, ap = rounds(e); S.append(dict(file=os.path.basename(f).split("_zip_")[-1][:-9], **link(ep, K, ap))); M.append(month(r[r.d >= 14610])); Y.append(daily(r[r.d >= 14610]))
        w = e[e.action_type.isin(["final", "non_final"]) & e.examiner_key.notna()]; q = w.d.values.astype("datetime64[D]").astype("datetime64[M]").astype("int64") // 3
        X.append(pd.DataFrame({"x": w.examiner_key.values, "q": 1970 + q // 4 + (q % 4) / 4}).groupby(["x", "q"]).size()); print("  %2d of %d  %-16s finals %8d  %.1f min" % (i, len(fs), S[-1]["file"], len(r), (time.time() - t) / 60), flush=True)
    os.makedirs(OUT, exist_ok=True); L = ["AFCP 21: panel checks, %d files" % len(fs)]; bad = []; s = pd.DataFrame(S); tot = s.drop(columns="file").sum()
    if not a.partial:
        for k, v in KNOWN.items():
            L.append("  %s %d known %d %s" % (k, C[k], v, "ok" if C[k] == v else "DIFFERS")); bad += [k] if C[k] != v else []
        for k, v in (("rce_rounds", 1224300), ("considered", 176173)): L.append("  %s %d known %d %s" % (k, tot[k], v, "ok" if tot[k] == v else "DIFFERS")); bad += [k] if tot[k] != v else []
    m = pd.concat(M).groupby(level=[0, 1, 2]).sum(); z = m[~m.index.get_level_values("au").str.startswith("29")].groupby("month")[["n", "resp182", "req182", "considered", "anyrce365"]].sum()
    if not a.partial:
        g = pd.read_csv(os.path.join(HERE, "tp_out", "t8", "tp08_month.csv")).groupby("month").n.sum().loc["2022-07":"2024-12"]; k = (z.n.reindex(g.index) / g - 1).abs().max(); L.append("  finals per month against tp08: largest gap %.4f %s" % (k, "ok" if k <= .01 else "DIFFERS")); bad += ["month"] if not k <= .01 else []
    L += ["", s.to_string(index=False), "", "share of RCE-ended rounds with an office action between: %.5f; considered %.5f" % (tot.action_between / max(tot.rce_rounds, 1), tot.considered_action_between / max(tot.considered, 1))]
    if bad: print("\n".join(L)); sys.exit("GATE FAIL: %s. Nothing written." % ", ".join(bad))
    if a.partial: print("\n".join(L)); print(z.tail(8)); print("PARTIAL TEST ONLY; nothing written"); return
    x = pd.concat(X).groupby(level=[0, 1]).sum().rename("actions").reset_index(); x["x"] = x.x.map(lambda v: hashlib.sha1(("afcp" + v).encode()).hexdigest()[:12]); x.to_csv(os.path.join(OUT, "afcp21_examiner.csv.gz"), index=False)
    s.to_csv(os.path.join(OUT, "afcp21_link.csv"), index=False); m.reset_index().to_csv(os.path.join(OUT, "afcp21_month.csv.gz"), index=False); y = pd.concat(Y).groupby(level=[0, 1]).sum().reset_index(); y["d"] = y.d.values.astype("datetime64[D]").astype(str); y.to_csv(os.path.join(OUT, "afcp21_daily.csv"), index=False)
    z = z.assign(year=z.index.str[:4]).groupby("year").sum(); z["response_share"] = z.resp182 / z.n; z["rce_share"] = z.anyrce365 / z.n; L += ["", z.round(4).to_string()]; open(os.path.join(OUT, "afcp21_summary.txt"), "w").write("\n".join(L) + "\n"); print("\n".join(L)); print("\nFINISHED: " + OUT)


if __name__ == "__main__": main()

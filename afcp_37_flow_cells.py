#!/usr/bin/env python3
"""
afcp_37_flow_cells.py -- AFCP velocity test, step 1 of 2: applications assigned to and terminated in each art unit, by quarter. Runs on the PC.

WHY       afcp_36 showed that a considered request ends more cases within a year. This asks whether the art unit as a whole moves faster:
          assigned minus terminated, terminations per examiner, and time from assignment to termination.
READS     the raw file wrapper zips (parser of metering_01, same edition as the event panel), because assignment is the event DOCK
          ("Case Docketed to Examiner in GAU"), which the event panel leaves out, and because applications still waiting are not in the panel.
Unit      utility applications: series 08 to 19, art unit not 29xx, 1661 or 1662.
Assigned  day of the first DOCK event, or of the first action or ending if that is earlier or DOCK is missing. Applications never assigned are counted only as filed.
State     open from assignment. Closed by a notice of allowance (N/=.) or an abandonment (ABN2 to ABN11, ABNX, ABNF). Open again on a later RCE, rejection or restriction, or when the
          ending is undone (NRAB, WABN, WPABN, ODPD17, M327-C, W/N=). Same day: openings, then the allowance, then the abandonment, then the undoing. Endings before assignment are left out.
          terminated = closed minus reopened, so assigned minus terminated is exactly the change in open applications.
Who       art unit and examiner are the latest on the file. Examiners get random numbers; the key is not kept.
GATES     final rejections by month from 2010 must equal afcp23_month.csv.gz exactly in every numbered art unit; codes that are not four digits (such as OPA) may differ
          by 5 in all, because this script keeps series 08 to 19 only (changed after the first run, where one rejection coded OPA differed). Also open applications must equal the sum of the flows. Else nothing is written.
OUTPUT    afcp_out/afcp37_flows.csv.gz   examiner x art unit x quarter; quarter 20094 holds everything up to the end of 2009
          afcp_out/afcp37_cohorts.csv.gz art unit x quarter of assignment (or of first action): closed at 1 to 4 years, and days open in the first 2, 3 and 4 years
RUN       python afcp_37_flow_cells.py --selftest
          python afcp_37_flow_cells.py --bulk "E:\\Storage\\Google Drive\\Dissertation\\bulk" --jobs 8
          python afcp_37_flow_cells.py --resume     repeats the checks and the writing from the saved counts, if a check stopped the run
No application numbers or names are written. ASCII. Needs numpy and pandas.
"""
import argparse, os, pickle, re, sys, tempfile, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime as dt
import numpy as np, pandas as pd
import metering_01_build_oa_panel as M
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "afcp_out"); E0 = dt.date(1970, 1, 1).toordinal(); SER = re.compile(r"^(0[89]|1\d)\d{6}$")
F = "filed assigned nodock reopened closed_alw closed_aba first left_wait nonfinal final restrict rce response request considered declined improper interview output".split(); FI = {k: i for i, k in enumerate(F)}
Y = (365, 730, 1095, 1460); C = ["n"] + ["closed%d" % h for h in Y] + ["open730", "open1095", "open1460"]
ALW = {"N/=."}; ABA = {"ABN2", "ABN3", "ABN4", "ABN6", "ABN7", "ABN8", "ABN10", "ABN11", "ABNX", "ABNF"}; UNDO = {"NRAB", "WABN", "WPABN", "ODPD17", "M327-C", "W/N="}
CODE = {"after_final_response": "response", "afcp_request": "request", "afcp_considered": "considered", "afcp_declined": "declined", "afcp_improper": "improper", "interview": "interview", "restriction": "restrict", "non_final": "nonfinal"}


def quarter(d):
    x = dt.date.fromordinal(d + E0); return 20094 if x.year < 2010 else x.year * 10 + (x.month + 2) // 3


def day(s):
    x = M.parse_date(s); return x.toordinal() - E0 if x else None


def events(rec, log):
    """Days by type for one application: mailed twins left out, one event of a type per day."""
    K = defaultdict(set)
    for code, desc, date in M.iter_events(rec, log):
        if code == "DOCK": t = "dock"
        elif code in UNDO: t = "undo"
        else:
            if M.is_mail_event(desc): continue
            t = M.action_type(code, desc)
            if t == "other" or (t == "final" and code != "CTFR") or (t == "rce" and code != "RCEX") or (t == "allowance" and code not in ALW) or (t == "abandonment" and code not in ABA): continue
        d = day(date)
        if d is not None and d > 0: K[t].add(d)
    return K


def follow(K):
    """Assignment day and the list of (day, change, kind) for one application: +1 assigned or reopened, -1 closed."""
    act = [min(K[t]) for t in ("non_final", "final", "allowance", "restriction") if K.get(t)]; dock = min(K["dock"]) if K.get("dock") else None
    if dock is None and not act: return None, [], False
    t0 = min(act + ([dock] if dock is not None else [])); path = [(t0, 1, "assigned")]; is_open = True
    ev = sorted([(d, 0, "rce") for d in K.get("rce", ())] + [(d, 0, "rej") for t in ("non_final", "final", "restriction") for d in K.get(t, ())] + [(d, 1, "closed_alw") for d in K.get("allowance", ())] + [(d, 2, "closed_aba") for d in K.get("abandonment", ())] + [(d, 3, "undo") for d in K.get("undo", ())])
    for d, r, k in ev:                                                # same day: openings are read before endings, allowance before abandonment
        if d < t0: continue
        if r in (1, 2) and is_open: path.append((d, -1, k)); is_open = False
        elif r in (0, 3) and not is_open: path.append((d, 1, "reopened")); is_open = True
    return t0, path, dock is None


def span(path, t0, h):
    """Days open in [t0, t0 + h) and whether closed at t0 + h."""
    n = 0; on = 0; last = t0
    for d, s, _ in path:
        if d > t0 + h: break
        if on: n += max(d, t0) - last
        on += s; last = max(d, t0)
    return n + (t0 + h - last if on else 0), int(on == 0)


def add(rec, log, flow, coh, fin, tally):
    app = str(M.resolve(rec, "app_num", log) or "").strip()
    if not SER.match(app): tally["other series"] += 1; return
    au = str(M.resolve(rec, "art_unit", log) or "").strip()
    if au.startswith("29") or au in ("1661", "1662"): tally["design or plant"] += 1; return
    x = M.resolve_examiner(rec, log)[0]; K = events(rec, log); tally["utility"] += 1

    def put(k, d): flow[(x, au, quarter(d))][FI[k]] += 1
    f = day(M.resolve(rec, "filing_date", log))
    if f is not None: put("filed", f)
    for d in K.get("final", ()):
        if d >= 14610: y = dt.date.fromordinal(d + E0); fin[("%d-%02d" % (y.year, y.month), au)] += 1
        put("final", d)
    for t, k in CODE.items():
        for d in K.get(t, ()): put(k, d)
    for d in K.get("rce", ()): put("rce", d)
    for d in set().union(*[K.get(t, set()) for t in ("non_final", "final", "allowance", "restriction", "advisory", "afcp_considered", "afcp_declined")]): put("output", d)
    t0, path, nodock = follow(K)
    if t0 is None: tally["not yet assigned"] += 1; return
    if nodock: put("nodock", t0)
    for d, s, k in path: put(k, d)
    merit = [min(K[t]) for t in ("non_final", "final", "allowance") if K.get(t)]; f1 = min(merit) if merit else None; c1 = next((d for d, s, k in path if s < 0), None)
    if f1 is not None: put("first", f1)
    lw = [d for d in (f1, c1) if d is not None]
    if lw: put("left_wait", min(lw))
    for kind, s0 in (("assigned", t0), ("first", f1)):
        if s0 is None: continue
        v = coh[(kind, au, quarter(s0))]; v[0] += 1
        if quarter(s0) == 20094: continue
        for i, h in enumerate(Y):
            o, z = span(path, s0, h); v[1 + i] += z
            if h > 365: v[4 + i] += o


SAVE = os.path.join(tempfile.gettempdir(), "afcp37_counts.pkl")      # holds examiner names: kept in the temporary folder, outside the repository, and deleted at the end


def work(src):
    lab, z, m = src; flow = defaultdict(lambda: [0] * len(F)); coh = defaultdict(lambda: [0] * len(C)); fin = Counter(); tally = Counter(); log = {}; fh = M.open_source_text(z, m)
    try:
        for o in M.iter_records(fh):
            r = M.to_record(o)
            if r is not None: add(r, log, flow, coh, fin, tally)
    finally: fh.close()
    return lab, dict(flow), dict(coh), fin, tally


def selftest():
    def rec(n, ev, au="2101", ex="DOE, JANE"): return {"applicationNumberText": n, "applicationMetaData": {"filingDate": "2014-06-01", "groupArtUnitNumber": au, "examinerNameText": ex}, "eventDataBag": [{"eventCode": c, "eventDescriptionText": t, "eventDate": d} for c, t, d in ev]}
    D = "Case Docketed to Examiner in GAU"; N, X, A, R, B = "Non-Final Rejection", "Final Rejection", "Notice of Allowance Data Verification Completed", "Request for Continued Examination (RCE)", "Abandonment -- Failure to Respond to an Office Action"
    S = [rec("14000001", [("DOCK", D, "2015-01-10"), ("DOCK", D, "2015-03-10"), ("CTNF", N, "2015-05-01"), ("MCTNF", "Mail " + N, "2015-05-05"), ("CTFR", X, "2015-11-01"), ("RCEX", R, "2016-01-15"), ("N/=.", A, "2016-05-01"), ("RCEX", R, "2016-06-01"), ("N/=.", A, "2016-08-01")]),
         rec("14000002", [("DOCK", D, "2015-01-20"), ("CTNF", N, "2015-06-01"), ("ABN2", B, "2016-01-05")]), rec("14000003", [("DOCK", D, "2015-02-01")]), rec("14000004", []), rec("29000001", [("DOCK", D, "2015-01-10")]), rec("14000005", [("DOCK", D, "2015-01-10")], au="2911"),
         rec("14000007", [("ABNX", "Abandonment -- During Preexam Processing", "2014-09-01"), ("WPABN", "Withdraw Pre-Exam Abandon", "2014-10-01"), ("DOCK", D, "2015-01-12"), ("CTNF", N, "2015-03-01"), ("ABN2", B, "2015-10-01"), ("NRAB", "Notice of Rescinded Abandonment in TCs", "2015-11-01"), ("A.NA", "Amendment after Notice of Allowance (Rule 312)", "2015-11-20")]),
         rec("14000006", [("CTNF", N, "2015-02-02"), ("CTFR", X, "2015-08-02"), ("N/=.", A, "2015-08-02")])]
    flow = defaultdict(lambda: [0] * len(F)); coh = defaultdict(lambda: [0] * len(C)); fin = Counter(); tally = Counter()
    for r in S: add(r, {}, flow, coh, fin, tally)
    g = pd.DataFrame([k + tuple(v) for k, v in flow.items()], columns=["x", "au", "q"] + F).groupby("q")[F].sum(); t = g.sum(); c = coh[("assigned", "2101", 20151)]
    want = dict(filed=6, assigned=5, nodock=1, reopened=2, closed_alw=3, closed_aba=2, first=4, left_wait=4, final=2, nonfinal=4, rce=2); bad = {k: (int(t[k]), v) for k, v in want.items() if t[k] != v}
    if c[:5] != [5, 2, 3, 3, 3]: bad["cohort"] = c
    o, z = span([(100, 1, ""), (200, -1, ""), (250, 1, ""), (300, -1, "")], 100, 365)
    if (o, z) != (150, 1): bad["span"] = (o, z)
    if tally["not yet assigned"] != 1 or tally["other series"] != 1 or tally["design or plant"] != 1 or fin[("2015-11", "2101")] != 1: bad["tally"] = dict(tally)
    print("SELF-TEST 37", "PASS" if not bad else "FAIL %s" % bad); return not bad


def finish(flow, coh, fin, tally, t):
    print(dict(tally)); g = pd.DataFrame([k + tuple(v) for k, v in flow.items()], columns=["x", "au", "q"] + F)
    w = pd.read_csv(os.path.join(OUT, "afcp23_month.csv.gz"), dtype={"au": str}); w = w[~w.au.fillna("").str.startswith("29") & ~w.au.isin(["1661", "1662"])].assign(au=lambda v: v.au.fillna("")).groupby(["month", "au"]).n.sum()
    j = pd.concat([w.rename("old"), pd.Series(fin, name="new").rename_axis(["month", "au"])], axis=1).fillna(0); j = j[j.index.get_level_values(0) >= "2010-01"]; d = (j.old - j.new).abs(); print("gate: %d cells, %d differ, final rejections %d before and %d now, largest difference %d" % (len(j), (d > 0).sum(), j.old.sum(), j.new.sum(), d.max()))
    num4 = np.array([bool(re.match(r"^\d{4}$", str(v))) for v in j.index.get_level_values(1)])
    if (d > 0).any(): print(j[d > 0].sort_index().tail(15).to_string())
    if (d[num4] > 0).any() or d[~num4].sum() > 5: sys.exit("GATE FAIL. Nothing written; the counts are saved, so --resume can repeat this step. Send me this output.")
    net = g.assigned + g.reopened - g.closed_alw - g.closed_aba; wait = g.assigned - g.left_wait; print("open applications at the end: %d; of these waiting for a first action: %d" % (net.sum(), wait.sum()))
    s = net.groupby(g.q).sum().sort_index().cumsum()
    if (s < 0).any() or wait.sum() < 0: sys.exit("GATE FAIL: negative stock. Nothing written.")
    y = g[g.q > 20094].groupby(g.q // 10)[["filed", "assigned", "nodock", "reopened", "closed_alw", "closed_aba", "first", "rce", "considered"]].sum(); print(y.to_string())
    nm = sorted(v for v in g.x.unique() if v); num = pd.Series(np.random.default_rng().permutation(len(nm)) + 1, index=nm); g["x"] = g.x.map(num).fillna(0).astype(int); g = g.sort_values(["au", "x", "q"])
    c = pd.DataFrame([k + tuple(v) for k, v in coh.items()], columns=["kind", "au", "q"] + C); c = c[c.q > 20094].sort_values(["kind", "au", "q"]); z = {"method": "gzip", "compresslevel": 9}
    g.to_csv(os.path.join(OUT, "afcp37_flows.csv.gz"), index=False, compression=z); c.to_csv(os.path.join(OUT, "afcp37_cohorts.csv.gz"), index=False, compression=z)
    print("GATES PASS\nwrote %d flow rows for %d examiners and %d cohort rows, %.1f minutes\nFINISHED" % (len(g), len(nm), len(c), (time.time() - t) / 60))
    if os.path.exists(SAVE): os.remove(SAVE)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--bulk"); p.add_argument("--jobs", type=int, default=4); p.add_argument("--selftest", action="store_true"); p.add_argument("--resume", action="store_true"); a = p.parse_args()
    if not selftest(): sys.exit("self-test failed; nothing written")
    if a.selftest: return
    if a.resume:
        with open(SAVE, "rb") as fh: finish(*pickle.load(fh), time.time())
        return
    if not a.bulk: sys.exit("give --bulk, the folder that holds the file wrapper zips")
    src = M.discover_sources(a.bulk); print("yearly files: %d, workers: %d" % (len(src), a.jobs), flush=True)
    if len(src) != 27: sys.exit("expected 27 files, as for the event panel; found %s" % [s[0] for s in src])
    t = time.time(); flow = defaultdict(lambda: np.zeros(len(F), "int64")); coh = defaultdict(lambda: np.zeros(len(C), "int64")); fin = Counter(); tally = Counter()
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, fu in enumerate(as_completed([ex.submit(work, s) for s in src]), 1):
            lab, f, c, n, y = fu.result()
            for k, v in f.items(): flow[k] += v
            for k, v in c.items(): coh[k] += v
            fin.update(n); tally.update(y); print("  %2d of %d  %-60s utility %9d  %.1f min" % (i, len(src), lab[-60:], y["utility"], (time.time() - t) / 60), flush=True)
    with open(SAVE, "wb") as fh: pickle.dump((dict(flow), dict(coh), fin, tally), fh)
    finish(flow, coh, fin, tally, t)


if __name__ == "__main__": main()

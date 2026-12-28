#!/usr/bin/env python3
r"""
afcp_episodes.py - AFCP episode reconstruction and art-unit behavioral map, built from
oa_events_panel.csv (stage 1). The count and hours consequences of an after-final round
are a deterministic accounting identity given the observed event sequence, so this reads
the ledger off the data rather than estimating it.

THE LEDGER (post-2010 count system; utility case)
    A serial case carries 2.0 counts: 1.25 first action + 0.25 final + 0.50 disposal.
    A disposal is an allowance, abandonment, OR the filing of an RCE. The first RCE opens
    a fresh 1.75-count cycle (1.0 + 0.25 + 0.50); later RCEs 1.5. AFCP grants the examiner
    up to 3 hours of NON-PRODUCTION time (plus interview time) to consider an after-final
    amendment, regardless of whether it is allowed; a request declined as "too extensive"
    (AFNE) draws no non-production time.

    Consequence, held constant across grant/decline when the applicant later RCEs: the
    counts are identical (the RCE pays the 0.50 disposal and opens the cycle either way).
    Only the non-production HOURS differ. The single path that changes the count
    trajectory is an AFCP grant that reaches allowance, which averts the RCE.

    Two management regimes therefore show up as an art-unit split:
      Path A ("paid more for one work-up"): grant AFCP (bank ~3 non-production hours),
        advisory, RCE (light 1.75-count rework). AFCP hours spent, RCE anyway = deadweight.
      Path B ("fast count / low inventory"): grant AFCP, allow, dispose fast, no RCE.

ROUND = a final rejection and everything up to the next disposal (allowance / RCE /
    abandonment). Within the round we record whether an AFCP request was filed (RAFC),
    its disposition (AFAC considered / AFNE declined / AFIR improper), whether an
    interview occurred (EXIN), and the terminal disposal.

ALLOWANCE ATTRIBUTION (the 90/120 rule you specified)
    Let FOA = final office action date, FOAR = after-final submission date, NOA =
    notice of allowance date.
      if FOAR - FOA <= 60 days:  allowance attributable iff NOA - FOA <= 90 days
      else:                      allowance attributable iff NOA - FOAR <= 120 days
    An RCE before a qualifying NOA => path = rce. A NOA beyond the window is quarantined
    as an anomaly (PALM-alarm / supervisor-notified / stuck with a legal instruments
    examiner territory), never counted as a clean AFCP allowance.

OUTPUTS (in --outdir)
    afcp_episodes.csv      one row per after-final round: app_num, examiner, art_unit,
                           episode_type (afcp/plain/immediate), disposition, had_interview,
                           path (allowance/rce/abandon/allowance_anomaly/pending),
                           days_foa_foar, days_to_terminal, afcp_hours, disposal_count,
                           rce_cycle_count, deadweight
    afcp_by_artunit.csv    per art unit: episode counts, grant rate, decline rate,
                           Path B share (grants->allowance), Path A/deadweight share
                           (grants->rce), non-production hours total and deadweight hours
    afcp_by_tc.csv         same rolled up to technology center (first 2 art-unit digits)
    afcp_episodes.log

USAGE
    python afcp_episodes.py --self-test
    python afcp_episodes.py --panel "E:\...\metering_out\oa_events_panel.csv"
"""

import argparse
import csv
import datetime as dt
import logging
import os
import sys
from collections import Counter, defaultdict

csv.field_size_limit(1 << 24)

FINAL = "final"
REQ = "afcp_request"
AFR = "after_final_response"
CON = "afcp_considered"
DEC = "afcp_declined"
IMP = "afcp_improper"
ITW = "interview"
ALLOW = "allowance"
RCE = "rce"
ABN = "abandonment"
RELEVANT = {FINAL, REQ, AFR, CON, DEC, IMP, ITW, ALLOW, RCE, ABN}
AFTERFINAL_MARKERS = {REQ, AFR}

EP_COLUMNS = ["app_num", "examiner_key", "art_unit", "foa_date", "episode_type",
              "disposition", "had_interview", "path", "days_foa_foar",
              "days_to_terminal", "afcp_hours", "disposal_count", "rce_cycle_count",
              "deadweight"]


def parse_date(s):
    if not s or len(s) < 10:
        return None
    try:
        return dt.date(int(s[0:4]), int(s[5:7]), int(s[8:10]))
    except ValueError:
        return None


def reconstruct_app(events, hrs, itw_hrs, fast_cut, hz_fast, hz_slow):
    """events: list of dicts {d(date), at, au, ex} sorted by date. Yield episode dicts."""
    n = len(events)
    prior_rce = 0
    k = 0
    while k < n:
        e = events[k]
        if e["at"] != FINAL:
            if e["at"] == RCE:
                prior_rce += 1
            k += 1
            continue
        foa_date, foa_au, foa_ex = e["d"], e["au"], e["ex"]
        had_afcp = False
        dispo = None
        had_itw = False
        foar_date = None
        sub_type = None
        terminal = None
        term_date = None
        j = k + 1
        while j < n:
            a = events[j]["at"]
            if a == FINAL:
                break
            if a == REQ:
                had_afcp = True
                if foar_date is None:
                    foar_date, sub_type = events[j]["d"], "afcp"
            elif a == AFR:
                if foar_date is None:
                    foar_date, sub_type = events[j]["d"], "plain"
            elif a in (CON, DEC, IMP):
                if dispo is None:
                    dispo = a
            elif a == ITW:
                had_itw = True
            elif a in (ALLOW, RCE, ABN):
                terminal, term_date = a, events[j]["d"]
                break
            j += 1

        # terminal path with the 90/120 allowance rule
        if terminal == ALLOW:
            if foar_date is not None:
                dff = (foar_date - foa_date).days
                if dff <= fast_cut:
                    ok = (term_date - foa_date).days <= hz_fast
                else:
                    ok = (term_date - foar_date).days <= hz_slow
                path = ALLOW if ok else "allowance_anomaly"
            else:
                path = "allowance_nofoar"
        elif terminal == RCE:
            path = RCE
        elif terminal == ABN:
            path = "abandon"
        else:
            path = "pending"

        etype = "afcp" if had_afcp else ("plain" if sub_type == "plain" else "immediate")
        afcp_hours = 0.0
        if dispo == CON:
            afcp_hours = hrs + (itw_hrs if had_itw else 0.0)
        disposal_count = 0.5 if terminal in (ALLOW, RCE, ABN) else 0.0
        rce_cycle = 0.0
        if terminal == RCE:
            rce_cycle = 1.75 if prior_rce == 0 else 1.5
        deadweight = 1 if (dispo == CON and terminal == RCE) else 0

        if etype in ("afcp", "plain"):   # only rounds where the applicant acted after final
            yield {
                "app_num": e.get("app", ""),
                "examiner_key": foa_ex, "art_unit": foa_au,
                "foa_date": foa_date.isoformat(),
                "episode_type": etype,
                "disposition": {CON: "considered", DEC: "declined",
                                IMP: "improper"}.get(dispo, ""),
                "had_interview": int(had_itw),
                "path": path,
                "days_foa_foar": (foar_date - foa_date).days if foar_date else "",
                "days_to_terminal": (term_date - foa_date).days if term_date else "",
                "afcp_hours": afcp_hours,
                "disposal_count": disposal_count,
                "rce_cycle_count": rce_cycle,
                "deadweight": deadweight,
            }
        # advance
        if terminal is not None:
            if terminal == RCE:
                prior_rce += 1
            k = j + 1
        else:
            k = j


def build(panel, outdir, log, hrs=3.0, itw_hrs=1.0, fast_cut=60, hz_fast=90, hz_slow=120):
    os.makedirs(outdir, exist_ok=True)
    # ---- pass 1: app_nums that saw an after-final submission ----
    keep = set()
    scanned = 0
    with open(panel, "r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            scanned += 1
            if scanned % 5_000_000 == 0:
                sys.stderr.write(f"\rpass1 scanned {scanned:,} apps {len(keep):,}")
                sys.stderr.flush()
            if row.get("is_mail") == "0" and row.get("action_type") in AFTERFINAL_MARKERS:
                ap = row.get("app_num")
                if ap:
                    keep.add(ap)
    sys.stderr.write(f"\rpass1 done: {len(keep):,} after-final apps\n")
    log.info("pass1: %d after-final applications", len(keep))

    # ---- pass 2: collect relevant events for those apps ----
    by_app = defaultdict(list)
    scanned = 0
    with open(panel, "r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            scanned += 1
            if scanned % 5_000_000 == 0:
                sys.stderr.write(f"\rpass2 scanned {scanned:,}")
                sys.stderr.flush()
            if row.get("is_mail") != "0":
                continue
            at = row.get("action_type")
            if at not in RELEVANT:
                continue
            ap = row.get("app_num")
            if ap not in keep:
                continue
            d = parse_date(row.get("event_date"))
            if d is None:
                continue
            by_app[ap].append({"d": d, "at": at, "au": row.get("art_unit") or "",
                               "ex": row.get("examiner_key") or "", "app": ap})
    sys.stderr.write(f"\rpass2 done: {len(by_app):,} apps with events\n")
    log.info("pass2: collected events for %d apps", len(by_app))

    # ---- reconstruct episodes ----
    out_path = os.path.join(outdir, "afcp_episodes.csv")
    n_ep = 0
    au = defaultdict(Counter)     # art_unit -> counters
    au_hours = defaultdict(float)
    au_dead_hours = defaultdict(float)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=EP_COLUMNS)
        w.writeheader()
        for ap, evs in by_app.items():
            evs.sort(key=lambda x: x["d"])
            for ep in reconstruct_app(evs, hrs, itw_hrs, fast_cut, hz_fast, hz_slow):
                w.writerow(ep)
                n_ep += 1
                a = ep["art_unit"]
                c = au[a]
                c["episodes"] += 1
                c[f"type_{ep['episode_type']}"] += 1
                if ep["episode_type"] == "afcp":
                    c["afcp"] += 1
                    if ep["disposition"] == "considered":
                        c["considered"] += 1
                        if ep["path"] == ALLOW:
                            c["grant_allow"] += 1
                        elif ep["path"] == RCE:
                            c["grant_rce"] += 1
                    elif ep["disposition"] == "declined":
                        c["declined"] += 1
                au_hours[a] += ep["afcp_hours"]
                if ep["deadweight"]:
                    au_dead_hours[a] += ep["afcp_hours"]
    log.info("reconstructed %d after-final episodes", n_ep)

    _write_au(outdir, au, au_hours, au_dead_hours, "afcp_by_artunit.csv", key=lambda a: a)
    _write_au(outdir, au, au_hours, au_dead_hours, "afcp_by_tc.csv",
              key=lambda a: (a[:2] if len(a) >= 2 else a), roll=True)
    log.info("Done. See afcp_episodes.csv, afcp_by_artunit.csv, afcp_by_tc.csv")
    return out_path


def _write_au(outdir, au, au_hours, au_dead_hours, fname, key, roll=False):
    agg = defaultdict(Counter)
    hrs = defaultdict(float)
    dead = defaultdict(float)
    for a, c in au.items():
        g = key(a)
        agg[g].update(c)
        hrs[g] += au_hours[a]
        dead[g] += au_dead_hours[a]
    cols = ["group", "episodes", "afcp", "considered", "declined", "grant_rate",
            "decline_rate", "pathB_allow_share", "pathA_rce_share", "afcp_hours_total",
            "deadweight_hours", "deadweight_share"]
    with open(os.path.join(outdir, fname), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for g in sorted(agg, key=lambda x: -agg[x]["afcp"]):
            c = agg[g]
            dispo = c["considered"] + c["declined"]
            granted_term = c["grant_allow"] + c["grant_rce"]
            grant_rate = c["considered"] / dispo if dispo else ""
            decline_rate = c["declined"] / dispo if dispo else ""
            pb = c["grant_allow"] / granted_term if granted_term else ""
            pa = c["grant_rce"] / granted_term if granted_term else ""
            dws = dead[g] / hrs[g] if hrs[g] else ""
            w.writerow([g, c["episodes"], c["afcp"], c["considered"], c["declined"],
                        f"{grant_rate:.4f}" if grant_rate != "" else "",
                        f"{decline_rate:.4f}" if decline_rate != "" else "",
                        f"{pb:.4f}" if pb != "" else "",
                        f"{pa:.4f}" if pa != "" else "",
                        f"{hrs[g]:.1f}", f"{dead[g]:.1f}",
                        f"{dws:.4f}" if dws != "" else ""])


def self_test(log):
    import tempfile
    tmp = tempfile.mkdtemp(prefix="afcp_ep_")
    panel = os.path.join(tmp, "oa_events_panel.csv")
    cols = ["app_num", "art_unit", "examiner_key", "event_date", "action_type", "is_mail"]

    def r(ap, au, ex, date, at):
        return {"app_num": ap, "art_unit": au, "examiner_key": ex,
                "event_date": date, "action_type": at, "is_mail": "0"}

    rows = []
    # App1: AFCP granted -> allowance within 90d of FOA (FOAR fast). Path B, no deadweight.
    rows += [r("1", "2100", "EXA", "2015-01-05", FINAL),
             r("1", "2100", "EXA", "2015-02-01", REQ),        # FOAR 27d (<=60)
             r("1", "2100", "EXA", "2015-02-10", CON),
             r("1", "2100", "EXA", "2015-03-20", ITW),
             r("1", "2100", "EXA", "2015-03-25", ALLOW)]      # NOA 79d from FOA <=90 -> OK
    # App2: AFCP granted -> RCE. Deadweight (considered hours then RCE).
    rows += [r("2", "2100", "EXA", "2015-01-05", FINAL),
             r("2", "2100", "EXA", "2015-02-01", REQ),
             r("2", "2100", "EXA", "2015-02-10", CON),
             r("2", "2100", "EXA", "2015-03-01", RCE)]
    # App3: AFCP declined -> RCE. No AFCP hours.
    rows += [r("3", "3600", "EXB", "2015-01-05", FINAL),
             r("3", "3600", "EXB", "2015-02-01", REQ),
             r("3", "3600", "EXB", "2015-02-10", DEC),
             r("3", "3600", "EXB", "2015-03-01", RCE)]
    # App4: AFCP granted, allowance but OUT of window (anomaly), FOAR slow path.
    rows += [r("4", "3600", "EXB", "2015-01-05", FINAL),
             r("4", "3600", "EXB", "2015-04-01", REQ),        # FOAR 86d (>60)
             r("4", "3600", "EXB", "2015-04-10", CON),
             r("4", "3600", "EXB", "2015-09-01", ALLOW)]      # NOA 153d from FOAR >120 -> anomaly
    with open(panel, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow(row)

    build(panel, tmp, log, hrs=3.0, itw_hrs=1.0)
    eps = list(csv.DictReader(open(os.path.join(tmp, "afcp_episodes.csv"),
                                   encoding="utf-8")))
    by = {e["app_num"]: e for e in eps}
    ok = True

    def check(cond, msg):
        nonlocal ok
        log.info("  self-test %-46s [%s]", msg, "OK" if cond else "FAIL")
        ok = ok and cond

    check(by["1"]["path"] == "allowance" and by["1"]["deadweight"] == "0"
          and float(by["1"]["afcp_hours"]) == 4.0,
          "App1 grant->allowance (PathB), hours=4 (3+interview)")
    check(by["2"]["path"] == "rce" and by["2"]["deadweight"] == "1"
          and float(by["2"]["afcp_hours"]) == 3.0,
          "App2 grant->RCE deadweight, hours=3")
    check(by["3"]["path"] == "rce" and by["3"]["disposition"] == "declined"
          and float(by["3"]["afcp_hours"]) == 0.0,
          "App3 decline->RCE, hours=0")
    check(by["4"]["path"] == "allowance_anomaly",
          "App4 out-of-window allowance quarantined as anomaly")
    check(by["2"]["rce_cycle_count"] == "1.75", "App2 first-RCE cycle = 1.75")

    au = {r["group"]: r for r in csv.DictReader(
        open(os.path.join(tmp, "afcp_by_artunit.csv"), encoding="utf-8"))}
    # AU2100: 1 grant->allow, 1 grant->RCE => PathB share 0.5, PathA share 0.5
    check(abs(float(au["2100"]["pathB_allow_share"]) - 0.5) < 1e-6
          and abs(float(au["2100"]["pathA_rce_share"]) - 0.5) < 1e-6,
          "AU2100 Path B/A shares == 0.5/0.5")
    check(abs(float(au["3600"]["decline_rate"]) - 0.5) < 1e-6,
          "AU3600 decline rate == 0.5 (1 declined of 2 dispositions)")

    if ok:
        log.info("SELF-TEST PASSED")
    else:
        log.error("SELF-TEST FAILED")
        sys.exit(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", default="oa_events_panel.csv")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--afcp-hours", type=float, default=3.0)
    ap.add_argument("--interview-hours", type=float, default=1.0)
    ap.add_argument("--fast-cutoff", type=int, default=60)
    ap.add_argument("--horizon-fast", type=int, default=90)
    ap.add_argument("--horizon-slow", type=int, default=120)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    log = logging.getLogger("afcp_ep")
    log.setLevel(logging.INFO)
    log.propagate = False
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(sh)

    if args.self_test:
        self_test(log)
        return
    if not os.path.exists(args.panel):
        log.error("panel not found: %s", args.panel)
        sys.exit(1)
    outdir = args.outdir or os.path.dirname(os.path.abspath(args.panel))
    os.makedirs(outdir, exist_ok=True)
    fh = logging.FileHandler(os.path.join(outdir, "afcp_episodes.log"))
    fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log.addHandler(fh)
    build(args.panel, outdir, log, hrs=args.afcp_hours, itw_hrs=args.interview_hours,
          fast_cut=args.fast_cutoff, hz_fast=args.horizon_fast, hz_slow=args.horizon_slow)


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
afcp_32_coding.py -- AFCP paper: is an after-final response recorded the same way before and after the pilot ended? Runs on the PC (all 27 event files).

WHY     Outside review of 2026-12-27: afcp_21 and afcp_23 count a response when either code appears, A.NE (response after final) or RAFC (pilot request).
        RAFC ended with the pilot. If some pilot filings had no A.NE, responses would fall in the record without any change in filings.
STATUS  Added after the main result was known. On two of the 27 files (filing years 2010 and 2023), read before this script was written, almost every request also had an A.NE.
DOES    1  utility rounds with a pilot request within 182 days, by whether and when an A.NE appears in the same round
        2  finals of January to May, each year: share with a response by either code, by A.NE alone, and with an advisory action within 212 days
        3  responses by date and by days since the final rejection, A.NE alone, so that Figure 1 and Table B1 can be refitted on one definition
GATE    (all files) utility final rejections 3,916,527; responses by either code, by month, equal to afcp_out/afcp23_month.csv.gz. Otherwise nothing is written.
RUN     python afcp_32_coding.py --selftest
        python afcp_32_coding.py --data "E:\\Storage\\Google Drive\\Dissertation\\metering_out"
Writes afcp_out/afcp32_*. Reads only elsewhere. No application numbers or names are written. ASCII. Needs numpy and pandas.
"""
import argparse, glob, os, sys, time
import numpy as np, pandas as pd
import afcp_21_panel_checks as P
import afcp_23_outcomes as Q
OUT, NONE, MUL = P.OUT, P.NONE, P.MUL
P.KEEP = P.KEEP + ["advisory"]          # rounds() then also returns the advisory actions


def build(e):
    r, K, apps = P.rounds(e); a, d = r.a.values.astype("int64"), r.d.values; nf = np.minimum(P.first(K["final"], a, d, np.full(len(r), MUL - 1)), MUL - 1)
    r["ane"] = P.first(K["after_final_response"], a, d, np.minimum(r.end.values, nf), strict=False); r["adv"] = P.first(K["advisory"], a, d, nf, strict=False); s = apps.str[:2].values[a]
    return r[~(r.au.str.startswith("29") | r.au.isin(["1661", "1662"]) | np.isin(s, ["29", "35"])) & (r.d >= 14610)].copy()


def count(r):
    d = r.d.values; mo = d.astype("datetime64[D]").astype("datetime64[M]").astype(str); g = r.ane.values - r.req.values; q = r.req.values - d <= 182
    cls = np.select([r.ane.values >= NONE, g == 0, g < 0, g <= 7], ["no A.NE", "same day", "A.NE earlier", "A.NE 1 to 7 days later"], "A.NE more than 7 days later")
    c = pd.DataFrame({"year": pd.Series(mo).str[:4].values[q], "timing": cls[q]}).groupby(["year", "timing"]).size().rename("n")
    m = pd.DataFrame({"month": mo, "n": 1, "either182": (r.resp.values - d <= 182).astype(int), "ane182": (r.ane.values - d <= 182).astype(int), "req182": q.astype(int), "advisory212": (r.adv.values - d <= 212).astype(int)}).groupby("month").sum()
    w = r[r.ane.values - d <= 182]; day = w.groupby(["ane", "later"]).size().rename("ane_n").rename_axis(["d", "later"]); qq = w.d.values.astype("datetime64[D]").astype("datetime64[M]").astype("int64") // 3
    return c, m, day, w.assign(q=qq, age=w.ane - w.d).groupby(["q", "age", "later"]).size().rename("ane_n")


def selftest():
    if not Q.selftest(): return False
    B = [("12000001", "final", "CTFR", "2024-01-05"), ("12000001", "afcp_request", "RAFC", "2024-02-04"), ("12000001", "after_final_response", "A.NE", "2024-02-04"), ("12000001", "advisory", "CTAV", "2024-02-20"),
         ("12000002", "final", "CTFR", "2024-01-05"), ("12000002", "afcp_request", "RAFC", "2024-02-04"), ("12000003", "final", "CTFR", "2024-01-05"), ("12000003", "after_final_response", "A.NE", "2024-02-01"), ("12000003", "afcp_request", "RAFC", "2024-02-04"),
         ("12000004", "final", "CTFR", "2024-01-05"), ("29000001", "final", "CTFR", "2024-01-05"), ("29000001", "after_final_response", "A.NE", "2024-02-01")]
    e = pd.DataFrame(B, columns=["app_num", "action_type", "event_code", "x"]); e["d"] = pd.to_datetime(e.x).values.astype("datetime64[D]").astype("int64"); e["art_unit"] = "2101"; c, m, day, age = count(build(e))
    ok = c.to_dict() == {("2024", "same day"): 1, ("2024", "no A.NE"): 1, ("2024", "A.NE earlier"): 1} and m.iloc[0].tolist() == [4, 3, 2, 3, 1] and day.sum() == 2 and age.sum() == 2
    print("SELF-TEST 32", "PASS" if ok else "FAIL"); return bool(ok)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--data"); p.add_argument("--selftest", action="store_true"); p.add_argument("--partial", action="store_true", help="test on some of the files; nothing written"); a = p.parse_args()
    if not selftest(): sys.exit("self-test failed; nothing written")
    if a.selftest: return
    fs = sorted(glob.glob(os.path.join(a.data, "oa_events_panel.part_*.csv"))); t = time.time(); R = []
    if len(fs) != 27 and not a.partial: sys.exit("expected 27 event files, found %d" % len(fs))
    for i, f in enumerate(fs, 1): R.append(count(build(P.read(f)[0]))); print("  %2d of %d  %.1f min" % (i, len(fs), (time.time() - t) / 60), flush=True)
    C, M, D, G = [pd.concat(x).groupby(level=list(range(x[0].index.nlevels))).sum() for x in zip(*R)]; T = C.unstack().fillna(0).astype(int); T.loc["All"] = T.sum(); T["requests"] = T.sum(axis=1); T["percent with no A.NE"] = (100 * T["no A.NE"] / T.requests).round(2)
    z = M[M.index.str[5:7].astype(int) <= 5]; z = z.groupby(z.index.str[:4]).sum(); S = z.div(z.n, axis=0).drop(columns="n") * 100; S.insert(0, "finals", z.n)
    L = ["AFCP 32: how after-final responses are coded, utility applications", "", "1. Rounds with a pilot request within 182 days, by year of the final rejection and timing of the A.NE", T.to_string(), "", "2. Final rejections of January to May, percent", S.round(2).to_string()]
    if a.partial: print("\n".join(L)); print("PARTIAL TEST ONLY; nothing written"); return
    old = pd.read_csv(os.path.join(OUT, "afcp23_month.csv.gz")).groupby("month")[["n", "resp182", "req182"]].sum()
    if M.n.sum() != 3916527 or not (M.index.equals(old.index) and (M[["n", "either182", "req182"]].values == old.values).all()): sys.exit("GATE FAIL (%d finals): counts differ from afcp_23. Nothing written." % M.n.sum())
    L.insert(1, "GATE PASS: 3,916,527 finals; responses and requests equal afcp_23 in all %d months" % len(M))
    T.to_csv(os.path.join(OUT, "afcp32_timing.csv")); M.reset_index().to_csv(os.path.join(OUT, "afcp32_month.csv"), index=False); D = D.reset_index(); D["d"] = D.d.values.astype("datetime64[D]").astype(str); D.to_csv(os.path.join(OUT, "afcp32_daily.csv.gz"), index=False)
    G = G.reset_index(); G["q"] = 1970 + G.q // 4 + (G.q % 4) / 4; G.to_csv(os.path.join(OUT, "afcp32_age.csv.gz"), index=False); open(os.path.join(OUT, "afcp32_summary.txt"), "w").write("\n".join(L) + "\n"); print("\n".join(L)); print("\nFINISHED: " + OUT)


if __name__ == "__main__": main()

#!/usr/bin/env python3
"""
afcp_38_velocity_tests.py -- AFCP velocity test, step 2 of 2: did applications move through the art units faster?

RULES     AFCP_38_VELOCITY_DESIGN.md, fixed before any flow was computed. This script was committed before it was run on the real outcomes.
READS     afcp_out/afcp37_flows.csv.gz and afcp37_cohorts.csv.gz. Numbered art units in the eight technology centers.
Details fixed here, where the design left them open
  terminated     closed by allowance or abandonment, less reopened. Outcomes of tests 2 and 3 are sums over the quarter and the next three.
  active         an examiner with at least one recorded action in the art unit in the quarter; check: at least five.
  plain          after-final responses less pilot requests, not below zero. Decided = considered, declined or improper.
  test 2         examiner's art unit = the one with most of his or her actions in the quarter. Effects: examiner x half, art unit x quarter. Weight 1.
  test 3         art units with five or more active examiners; everything per active examiner of the starting quarter; weight = active examiners.
                 Turnover = percent of the applications open at the start that are terminated in the four quarters.
  test 4         art units with five or more active examiners in both years; quarters 1 to 3 of year Y less year Y - 1, on requests considered per examiner
                 and quarter from the third quarter of Y - 3 to the end of Y - 2; effects of technology centers.
  leniency       habit x (decided requests + plain responses) is held fixed, so the estimate is what the habit does for requests beyond what it does for plain responses,
                 as in test B of afcp_36. The design had habit x plain responses alone; on simulated outcomes that counted general leniency as an effect of the pilot.
                 Changed before any real outcome was computed.
  estimates are per 100 requests considered (tests 2 and 3), and per request considered per examiner and quarter (test 4)
RUN       python afcp_38_velocity_tests.py --selftest ; python afcp_38_velocity_tests.py
ASCII. Needs numpy and pandas.
"""
import argparse, json, sys
import numpy as np, pandas as pd
import afcp_36_effect_tests as T
R, TC, codes, iv = T.R, T.TC, T.codes, T.iv; L, O = [], {}
SUMS = ["assigned", "term", "first", "rejections", "rce", "considered", "decided", "plain", "output", "wait"]


def say(s=""): print(s, flush=True); L.append(str(s))


def line(k, r, u=1): return "  %-40s %+8.2f (%.2f)  95%% %+8.2f to %+8.2f   n %7d" % (k, r["b"] / u, r["se"] / u, (r["b"] - 1.96 * r["se"]) / u, (r["b"] + 1.96 * r["se"]) / u, r["n"])


def load():
    g = pd.read_csv(R + "afcp37_flows.csv.gz", dtype={"au": str}); g = g[g.au.fillna("").str.fullmatch(r"\d{4}")]; g["tc"] = g.au.str[:2].astype(int); g = g[g.tc.isin(TC)].copy()
    g["term"] = g.closed_alw + g.closed_aba - g.reopened; g["rejections"] = g.nonfinal + g.final; g["decided"] = g.considered + g.declined + g.improper; g["plain"] = (g.response - g.request).clip(lower=0); g["wait"] = g.assigned - g.left_wait
    g["t"] = (g.q // 10) * 4 + g.q % 10 - 1; return g


def ahead(s, unit, cols, k=4):
    """Sums of cols over the quarter and the next k - 1, by unit; quarters without a row count as zero."""
    p = s.groupby([unit, "t"])[cols].sum(); u = p.index.levels[0]; lo, hi = s.t.min(), s.t.max(); full = pd.MultiIndex.from_product([u, range(lo, hi + k)], names=[unit, "t"]); p = p.reindex(full, fill_value=0); n = hi + k - lo
    a = p.values.reshape(len(u), n, len(cols)); c = np.concatenate([np.zeros((len(u), 1, len(cols)), a.dtype), a.cumsum(1)], axis=1); f = np.full(a.shape, np.nan); f[:, :n - k + 1] = c[:, k:] - c[:, :n - k + 1]
    return pd.DataFrame(f.reshape(-1, len(cols)), index=full, columns=[v + "4" for v in cols])


def habit(s, unit, least=10):
    d = s[s.t.between(8060, 8098)].copy(); d["half"] = (d.t // 4 + d.t % 4) % 2; a = d.groupby([unit, "half"])[["considered", "decided"]].sum().unstack(fill_value=0); ok = (a["decided"] >= least).all(axis=1); r = (a["considered"] / a["decided"])[ok]
    return pd.concat([pd.DataFrame({unit: r.index, "half": h, "z": r[1 - h].values}) for h in (0, 1)])


def panel2(g):
    m = g[(g.x > 0) & (g.t >= 8056)]; h = m.sort_values("output").drop_duplicates(["x", "t"], keep="last").set_index(["x", "t"]).au; s = m.groupby(["x", "t"], as_index=False)[SUMS].sum()
    z = habit(s, "x"); f = ahead(s[s.x.isin(z.x)], "x", ["term", "first", "rejections", "rce", "output"]); s = s[s.t.between(8060, 8098) & (s.output > 0)].copy(); s["half"] = (s.t // 4 + s.t % 4) % 2; s = s.merge(z, on=["x", "half"]).merge(f.reset_index(), on=["x", "t"]); s["au"] = h.reindex(pd.MultiIndex.from_frame(s[["x", "t"]])).values; return s


def test2(s, y):
    one = np.ones(len(s)); r = iv(s[y].values.astype(float), s.considered.values.astype(float), s.z.values * s.decided.values, [s.decided.values, s.plain.values, s.z.values * (s.decided.values + s.plain.values)], one, [codes(s.x, s.half), codes(s.au, s.t)], s.x.values); return r


def lean2(s, y):
    """Habit x plain responses, with habit x decided requests in the same equation, both in reduced form."""
    one = np.ones(len(s)); a = s.z.values * s.plain.values; b = s.z.values * s.decided.values; c = [s.decided.values, s.plain.values]; fe = [codes(s.x, s.half), codes(s.au, s.t)]; v = s[y].values.astype(float)
    return iv(v, a, a, c + [b], one, fe, s.x.values), iv(v, b, b, c + [a], one, fe, s.x.values)


def panel3(g, least=1):
    act = g[(g.x > 0) & (g.output >= least)].groupby(["au", "t"]).x.nunique().rename("act"); s = g.groupby(["au", "t"], as_index=False)[SUMS].sum().sort_values(["au", "t"]); s["tc"] = s.au.str[:2].astype(int); s["open"] = (s.assigned - s.term).groupby(s.au).cumsum() - (s.assigned - s.term)
    z = habit(s, "au"); f = ahead(s[s.t >= 8056], "au", ["assigned", "term", "first", "rejections", "rce"]).reset_index(); s = s.merge(act.reset_index(), on=["au", "t"]); s = s[s.t.between(8060, 8098) & (s.act >= 5) & (s.open > 0)].copy(); s["half"] = (s.t // 4 + s.t % 4) % 2
    s = s.merge(z, on=["au", "half"]).merge(f, on=["au", "t"]); s["net4"] = s.assigned4 - s.term4; s["turn4"] = 100 * s.term4 / s.open * s.act; return s          # turn4 is divided by examiners below, like the counts


def test3(s, y):
    e = s.act.values.astype(float); d, p = s.decided.values / e, s.plain.values / e; return iv(s[y].values / e, s.considered.values / e, s.z.values * d, [d, p, s.z.values * (d + p)], e, [codes(s.au, s.half), codes(s.tc, s.t)], s.au.values, N=len(s))


def test4(g, Y, y):
    a = g[(g.x > 0) & (g.output > 0)].groupby(["au", "t"]).x.nunique(); c = g.groupby(["au", "t"])[["considered", "assigned", "term", "first"]].sum(); c["act"] = a; c = c.reset_index().fillna({"act": 0}); b = c[c.t.between((Y - 3) * 4 + 2, (Y - 2) * 4 + 3)].groupby("au")[["considered", "act"]].sum(); ex = (b.considered / b.act)[b.act >= 30]
    q = c[(c.t % 4 <= 2)]; s = {k: q[q.t // 4 == k].groupby("au")[["assigned", "term", "first", "act"]].sum() for k in (Y - 1, Y)}; i = s[Y].index.intersection(s[Y - 1].index).intersection(ex.index); i = i[(s[Y].act[i] >= 15) & (s[Y - 1].act[i] >= 15)]; v = {k: s[k].loc[i] for k in s}
    if y == "turn": st = (c.assigned - c.term).groupby(c.au).cumsum() - (c.assigned - c.term); o = {k: st[c.t == k * 4].set_axis(c.au[c.t == k * 4]).reindex(i) for k in s}; f = {k: 100 * v[k].term / o[k] for k in s}
    else: f = {k: (v[k].assigned - v[k].term if y == "net" else v[k][y]) / v[k].act for k in s}
    w = 1 / (1 / v[Y].act + 1 / v[Y - 1].act); d = (f[Y] - f[Y - 1]); ok = np.isfinite(d.values); z = ex[i].values[ok]; return iv(d.values[ok], z, z, [], w.values[ok], [codes(i.str[:2].values[ok])], i.values[ok], N=ok.sum())


def selftest(g):
    """Real requests and habits, invented outcomes: a planted effect of considering, lenient examiners who also consider more, and general differences."""
    ok = True; s = panel2(g); rng = np.random.default_rng(1); x = pd.factorize(s.x)[0]; base = rng.gamma(16, 1.5, x.max() + 1)[x]
    for b in (0.10, 0.0):
        e = []
        for _ in range(8): s["fake"] = rng.poisson(base + (0.4 + 0.2 * s.z) * (s.decided + s.plain) + b * s.considered); e.append(test2(s, "fake"))
        m, sd, se = np.mean([r["b"] for r in e]), np.std([r["b"] for r in e], ddof=1), np.mean([r["se"] for r in e]); good = abs(m - 100 * b) < 3 * sd / 8 ** .5 + 1; ok &= good; print("  true effect %+5.1f per 100: found %+6.2f (spread %.2f, standard error %.2f)  %s" % (100 * b, m, sd, se, "ok" if good else "WRONG"))
    p = pd.DataFrame({"au": ["1601"] * 3, "t": [0, 1, 3], "v": [1, 2, 4]}); f = ahead(p, "au", ["v"]).v4.values; good = f[0] == 7 and f[1] == 6 and f[3] == 4; ok &= good; print("  sums ahead", f[:4], "ok" if good else "WRONG"); print("SELF-TEST 38", "PASS" if ok else "FAIL"); return ok


def describe(g):
    end = 2025; Y = range(2010, end + 1); A = {}
    for nm, d in [("whole Office", g)] + [("center %d00" % t, g[g.tc == t]) for t in TC]:
        a = d[(d.x > 0)]; act = a[a.output > 0].groupby("t").x.nunique(); act5 = a[a.output >= 5].groupby("t").x.nunique(); s = d.groupby("t")[SUMS].sum(); st = (s.assigned - s.term).cumsum(); wt = s.wait.cumsum(); r = []
        for y in Y:
            v = s[s.index // 4 == y].sum(); ac = act[act.index // 4 == y].mean(); a5 = act5[act5.index // 4 == y].mean(); o = st[y * 4 - 1]; w = wt[y * 4 - 1]
            r.append(dict(year=y, assigned=v.assigned, terminated=v.term, net=v.assigned - v.term, examiners=ac, examiners5=a5, asg_per=v.assigned / ac, term_per=v.term / ac, term_per5=v.term / a5, net_per=(v.assigned - v.term) / ac, first_per=v["first"] / ac, rej_per=v.rejections / ac, rce_per=v.rce / ac, open=o, waiting=w, in_exam=o - w, turnover=100 * v.term / o, turn_exam=100 * v.term / (o - w)))
        A[nm] = pd.DataFrame(r).set_index("year")
    return A


def cohorts():
    c = pd.read_csv(R + "afcp37_cohorts.csv.gz", dtype={"au": str}); c = c[c.au.fillna("").str.fullmatch(r"\d{4}")]; c = c[c.au.str[:2].astype(int).isin(TC)]; c["year"] = c.q // 10; g = c.groupby(["kind", "year"]).sum(numeric_only=True); o = pd.DataFrame({"n": g.n})
    for h in (365, 730, 1095, 1460): o["closed %dy" % (h // 365)] = (100 * g["closed%d" % h] / g.n).where(g.index.get_level_values(1) + h // 365 <= 2025)
    for h in (730, 1095, 1460): o["months open of first %d" % (h // 365 * 12)] = (g["open%d" % h] / g.n / 30.4375).where(g.index.get_level_values(1) + h // 365 <= 2025)
    return o


def main():
    p = argparse.ArgumentParser(); p.add_argument("--selftest", action="store_true"); a = p.parse_args(); g = load()
    if not selftest(g): sys.exit("self-test failed")
    if a.selftest: return
    pd.set_option("display.width", 250); say("AFCP 38: velocity. rows %d, art units %d, examiners %d" % (len(g), g.au.nunique(), g.x.nunique())); A = describe(g); O["years"] = {k: v.reset_index().to_dict("list") for k, v in A.items()}
    say("\n1. DID THE OFFICE MOVE FASTER? per = per active examiner, year"); say(A["whole Office"].round(1).to_string()); E = ((2010, 2012), (2015, 2019), (2022, 2024)); say("\n  eras: turnover, percent of open applications terminated in a year; and per examiner and year: terminated, net, first actions")
    for k, v in A.items(): say("  %-14s " % k + " | ".join("%d-%d turnover %5.1f term %5.1f net %+5.1f first %5.1f" % (e[0], e[1], *v.loc[e[0]:e[1], ["turnover", "term_per", "net_per", "first_per"]].mean()) for e in E))
    c = cohorts(); say("\n  by year of assignment, and by year of first action"); say(c.round(1).to_string()); O["cohorts"] = c.reset_index().to_dict("list")
    s = panel2(g); NAMES = dict(term4="terminated", first4="first actions", rejections4="rejections", rce4="RCEs"); say("\n2. EXAMINER TEST, per 100 requests considered, over four quarters. examiners %d" % s.x.nunique()); O["test2"] = {}
    for y, n in NAMES.items(): r = test2(s, y); O["test2"][n] = r; say(line(n, r))
    say("  first stage %.2f (t %.0f). Size implied by afcp_36: about +8 terminated within a year" % (r["first"], r["first_t"]))
    for y in ("term4", "first4"): u, v = lean2(s, y); O["test2"]["habit x plain " + NAMES[y]] = u; O["test2"]["habit x requests " + NAMES[y]] = v; say(line(NAMES[y] + ": habit x plain responses", u)); say(line(NAMES[y] + ": habit x requests", v))
    for nm, m in (("before October 2020", s.t < 8083), ("from October 2020", s.t >= 8083)): r = test2(s[m], "term4"); O["test2"]["terminated " + nm] = r; say(line("terminated, " + nm, r))
    O["test3"] = {}
    for least in (1, 5):
        s = panel3(g, least); say("\n3. ART UNIT TEST, per 100 requests considered per examiner, over four quarters; active = %d or more actions. art units %d" % (least, s.au.nunique()))
        for y, n in (("net4", "net flow, assigned less terminated"), ("term4", "terminated"), ("first4", "first actions"), ("assigned4", "assigned"), ("rce4", "RCEs"), ("turn4", "turnover, points of open")): r = test3(s, y); O["test3"]["%s, active %d" % (n, least)] = r; say(line(n, r, 100 if y == "turn4" else 1) + ("   per ONE request per examiner" if y == "turn4" else ""))
        say("  first stage %.2f (t %.0f)" % (r["first"], r["first_t"]))
    say("\n4. END OF THE PILOT, change per request considered per examiner and quarter before it"); O["test4"] = {}
    for y, n in (("net", "net flow"), ("term", "terminated"), ("first", "first actions"), ("turn", "turnover, points")):
        for Y in range(2018, 2026): r = test4(g, Y, y); O["test4"]["%s %d" % (n, Y)] = r; say(line("%s, %d%s" % (n, Y, "  END OF PILOT" if Y == 2025 else ""), r, 100))
    open(R + "afcp38_velocity.txt", "w").write("\n".join(L) + "\n"); json.dump(O, open(R + "afcp38_velocity.json", "w"), indent=1, default=float); say("\nFINISHED")


if __name__ == "__main__": main()

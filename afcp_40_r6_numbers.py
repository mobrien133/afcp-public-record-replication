#!/usr/bin/env python3
"""
afcp_40_r6_numbers.py -- supporting numbers for the article: checks on the case-level estimate, groups, technology centers, and the Office-wide piles. EXPLORATORY: written after the results
of afcp_36 and afcp_38 were known. Uses the corrected cells (afcp35r).   WRITES afcp_out/afcp40_numbers.json and .txt   RUN python afcp_40_r6_numbers.py
"""
import json, numpy as np, pandas as pd
import afcp_36_effect_tests as T, afcp_38_velocity_tests as V
R = T.R; O, L = {}, []


def say(s): print(s, flush=True); L.append(str(s))


def B(s, y, extra=()):
    w = s.n.values.astype(float); q = s.req.values; return T.iv(s[y].values / w, s.con.values, s.z.values * q, [s.later.values, s.small.values, s.later.values * q, s.small.values * q] + [e * q for e in extra], w, [T.codes(s.x, s.half), T.codes(s.au, s.period, q)], s.x.values)


c = T.prepare(pd.read_csv(R + "afcp35r_cells.csv.gz", dtype={"au": str})); h = T.habit(c); s = T.sample(c, h, [0, 1, 2, 3], 20245); s7 = s[s.period <= 20236]
O["sample"] = dict(examiners=int(h.x.nunique()), decided=int(s[s.req == 1].n.sum()), considered=int(s[s.con == 1].n.sum()), plain=int(s[s.req == 0].n.sum()), all_decided=int(c[c.live & c.kind.isin([1, 2, 3])].n.sum())); say(O["sample"])
z = h.z; O["habit"] = dict(mean=100 * z.mean(), p10=100 * z.quantile(.1), p90=100 * z.quantile(.9)); say(O["habit"])
d = s7[s7.req == 1]; O["raw730"] = {str(k): {y: 100 * d[d.kind == k][y].sum() / d[d.kind == k].n.sum() for y in ("cls730", "alw730", "aba730", "acts", "rces")} for k in (1, 2)}; say(O["raw730"])
O["groups"] = {}
for nm, m in (("no earlier RCE", s.later == 0), ("earlier RCE", s.later == 1), ("large", s.small == 0), ("small", s.small == 1)):
    for y in ("cls365", "alw365"): O["groups"][nm + " " + y] = r = B(s[m], y); say(T.line(nm + " " + y, r))
pl = c[c.live & (c.kind == 0)].groupby(["x", "half"])[["n", "cls365", "alw365"]].sum().unstack(fill_value=0); O["lenient"] = {}
for y in ("cls365", "alw365"):
    ok = (pl["n"] >= 20).all(axis=1); r = (pl[y] / pl["n"])[ok]; both = r.mean(axis=1); s2 = s[s.x.isin(r.index)].copy(); s2["len2"] = s2.x.map(both); e = s2[s2.req == 1].copy(); w = e.n.values.astype(float); e["bin"] = pd.qcut(e.len2.rank(method="first"), 20, labels=False)
    O["lenient"][y] = dict(same=B(s2, y), free=B(s2, y, [s2.len2.values]), bands=T.iv(e[y].values / w, e.con.values, e.z.values, [e.later.values, e.small.values] + [(e.bin == k).astype(float).values for k in range(1, 20)], w, [T.codes(e.au, e.period)], e.x.values), examiners=int(s2.x.nunique()), corr=float(r[0].corr(r[1])))
    a, p = T.testA(s, y), T.check(s, y); O["lenient"][y]["break_even"] = a["rf"] / p["b"]
    for k in ("same", "free", "bands"): say(T.line(y + " " + k, O["lenient"][y][k]))
    say("break-even weight %.2f, examiners %d, corr %.2f" % (a["rf"] / p["b"], s2.x.nunique(), O["lenient"][y]["corr"]))
O["eras"] = {}
for e in ((2015, 2017), (2018, 2021), (2022, 2024)):
    q = s[s.year.between(*e)]; O["eras"]["%d-%d" % e] = dict(alw365=B(q, "alw365"), rces=B(q[q.period <= 20236], "rces")); say("%s allowed %s" % (e, T.line("", O["eras"]["%d-%d" % e]["alw365"])))
O["year_raw"] = {str(k): (100 * s[s.kind == k].groupby("year").cls365.sum() / s[s.kind == k].groupby("year").n.sum()).round(3).to_dict() for k in (1, 2)}; say(O["year_raw"])
g = V.load(); q = g.groupby("t")[["filed", "assigned", "left_wait", "first", "term"]].sum(); st = q.cumsum(); O["pile"] = {}
for y in range(2010, 2025):
    b = st.loc[y * 4 - 1]; v = q[q.index // 4 == y].sum(); O["pile"][y] = dict(waiting=int(b.filed - b.left_wait), exam=int(b.left_wait - b.term), first=int(v["first"]), term=int(v.term), months_wait=12 * (b.filed - b.left_wait) / v["first"], months_exam=12 * (b.left_wait - b.term) / v.term)
say(pd.DataFrame(O["pile"]).T.round(1).to_string()); O["assigned"] = {"%dQ%d" % (t // 4, t % 4 + 1): int(q.assigned[t]) for t in q.index if t >= 8076}; O["filed"] = {"%dQ%d" % (t // 4, t % 4 + 1): int(q.filed[t]) for t in q.index if t >= 8076}
# examiner test with the examiner's open cases and actions of the quarter held fixed
k = g[g.x > 0].groupby(["x", "t"])[["left_wait", "term", "assigned", "wait"]].sum().sort_index(); m = k.groupby(level=0).cumsum(); k["exam_open"] = (m.left_wait - m.term) - (k.left_wait - k.term); k["wait_open"] = m.wait - k.wait; p = V.panel2(g).merge(k[["exam_open", "wait_open"]].reset_index(), on=["x", "t"]); O["caseload"] = {}
for y in ("term4", "first4", "rejections4", "rce4"):
    zz = p.z.values; r = T.iv(p[y].values.astype(float), p.considered.values.astype(float), zz * p.decided.values, [p.decided.values, p.plain.values, zz * (p.decided.values + p.plain.values)] + [p[v].values.astype(float) for v in ("exam_open", "wait_open", "rejections", "rce", "first")], np.ones(len(p)), [T.codes(p.x, p.half), T.codes(p.au, p.t)], p.x.values); O["caseload"][y] = r; say(V.line(y + ", caseload held fixed", r))
# the size of the case-level estimate against the yearly work of the eight technology centers, 2015 to 2023 (added to the script 2026-12-28; the numbers had been computed apart)
E = json.load(open(R + "afcp36r_effects.json")); a1 = pd.read_csv(R + "afcp35r_cells.csv.gz"); k1 = a1[a1.kind == 1].groupby(a1.period // 10).n.sum().loc[2015:2023]; fl = g.groupby(g.q // 10)[["term", "rce"]].sum().loc[2015:2023]
O["scale"] = dict(considered=float(k1.mean()), extra_resolved=float(k1.mean() * E["B"]["cls365"]["b"] / 100), rce_saved=float(-k1.mean() * E["work"]["rces"]["b"] / 100), term=float(fl.term.mean()), rce=float(fl.rce.mean())); O["scale"]["pct_term"] = 100 * O["scale"]["extra_resolved"] / O["scale"]["term"]; O["scale"]["pct_rce"] = 100 * O["scale"]["rce_saved"] / O["scale"]["rce"]; say(O["scale"])
json.dump(O, open(R + "afcp40_numbers.json", "w"), indent=1, default=float); open(R + "afcp40_numbers.txt", "w").write("\n".join(L) + "\n"); print("FINISHED")

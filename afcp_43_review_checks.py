#!/usr/bin/env python3
"""
afcp_43_review_checks.py -- analyses added after an outside reading of draft R6 (2026-12-28). EXPLORATORY: every result here was computed after the main results were known.
READS  afcp35r_cells.csv.gz, afcp37_flows.csv.gz     WRITES afcp_out/afcp43_review.json and .txt     RUN python afcp_43_review_checks.py
"""
import json, numpy as np, pandas as pd
import afcp_36_effect_tests as T, afcp_38_velocity_tests as V, afcp_39_velocity_by_unit as U
R, codes = T.R, T.codes; O, L = {}, []


def say(s): print(s, flush=True); L.append(str(s))


def put(k, r): O[k] = r; say(T.line(k, r))


c = T.prepare(pd.read_csv(R + "afcp35r_cells.csv.gz", dtype={"au": str})); c["cls1095"] = c.alw1095 + c.aba1095; h = T.habit(c); s = T.sample(c, h, [0, 1, 2, 3], 20245)


def B(s, y, ctl=("later", "small"), fe="half", strata=False, z="z"):
    w = s.n.values.astype(float); q = s.req.values; C = [s[k].values * m for k in ctl for m in (1, q)]; x = [codes(s.x, s.half)] if fe == "half" else [codes(s.x, s.year)]; a = [codes(s.au, s.period, q, s.later, s.small)] if strata else [codes(s.au, s.period, q)]
    C += [s[z].values] if fe != "half" else []; v = s[y].values / w if y in s else y; return T.iv(v, s.con.values, s[z].values * q, C, w, x + a, s.x.values)


say("1. joint model: reduced form and first stage")
for y in ("cls365", "alw365", "aba365", "cls730", "alw730", "aba730"): put("joint " + y, B(s if "365" in y else s[s.period <= 20236], y)); say("     reduced form %.3f (%.3f), first stage %.4f (t %.1f)" % (O["joint " + y]["rf"], O["joint " + y]["rf_se"], O["joint " + y]["first"], O["joint " + y]["first_t"]))
say("2. balance: could the habit predict what was settled before the request?")
s["w_later"], s["w_small"] = s.later * s.n, s.small * s.n; put("balance earlier RCE", B(s, "w_later", ("small",))); put("balance small", B(s, "w_small", ("later",))); put("no control for earlier RCE", B(s, "cls365", ("small",))); put("effects by earlier RCE and size", B(s, "cls365", (), strata=True)); put("effects by earlier RCE and size, allowed", B(s, "alw365", (), strata=True))
say("3. same final rejections at one, two and three years"); O["horizon"] = {}
for last in (20225, 20215):
    q = s[s.period <= last]; O["horizon"][str(last)] = dict(n=int(q.n.sum()), examiners=int(q.x.nunique()))
    for y in ("cls", "alw", "aba"):
        for d in (365, 730, 1095): r = B(q, "%s%d" % (y, d)); O["horizon"][str(last)]["%s%d" % (y, d)] = r; say(T.line("to %d %s%d" % (last // 10, y, d), r))
say("4. other versions")
for y in ("cls365", "alw365"):
    put("examiner x year " + y, B(s, y, fe="year")); put("no improper " + y, B(s[s.kind != 3], y))
    old = c[c.live & c.kind.isin([1, 2, 3]) & (c.year <= 2017)]; a = old.groupby("x").n.sum(); k = old[old.kind == 1].groupby("x").n.sum().reindex(a.index, fill_value=0); e = (k / a)[a >= 20]; m = s[(s.year >= 2018) & s.x.isin(e.index)].copy(); m["z0"] = m.x.map(e)
    put("2018-24, alternate quarters " + y, B(m, y)); put("2018-24, habit of 2015-17 " + y, B(m, y, z="z0"))
    al = T.sample(c, h, [0, 1, 2, 3, 4], 20245)
    for nm, t in (("unrecorded as declined", 0), ("unrecorded as considered", 1)): u = al.copy(); u.loc[u.kind == 4, "con"] = t; put(nm + " " + y, B(u, y))
O["earlier habit examiners"] = int(m.x.nunique()); q = s[s.period <= 20236]; put("examiner x year rces", B(q, "rces", fe="year")); q = m[m.period <= 20236]; put("2018-23, habit of 2015-17 rces", B(q, "rces", z="z0"))
say("5. decline between periods with the covariance of the two samples")


def score(s, y):
    w = s.n.values.astype(float); q = s.req.values; X = np.column_stack([s[y].values / w, s.con.values, s.z.values * q, s.later.values, s.small.values, s.later.values * q, s.small.values * q]); f = [codes(s.x, s.half), codes(s.au, s.period, q)]; M = T.demean(X, w, f) * np.sqrt(w)[:, None]; Y, C = M[:, :3], M[:, 3:]; Y = Y - C @ np.linalg.lstsq(C, Y, rcond=None)[0]; y, x, z = Y.T; b = z @ y / (z @ x); G = s.x.nunique(); N = w.sum(); used = sum(len(np.unique(v)) for v in f) + 4
    return b, pd.Series(np.sqrt(w) * 0 + z * (y - b * x) / (z @ x), index=s.x.values).groupby(level=0).sum() * np.sqrt(G / (G - 1) * N / (N - used))


(b0, u0), (b1, u1) = score(s[s.year <= 2017], "cls365"), score(s[s.year >= 2022], "cls365"); O["decline"] = dict(b=100 * (b1 - b0), se=100 * np.sqrt((u1.sub(u0, fill_value=0) ** 2).sum()), shared=int(len(u0.index.intersection(u1.index)))); say(O["decline"])
say("6. examiner test: which caseload controls")
g = V.load(); k = g[g.x > 0].groupby(["x", "t"])[["left_wait", "term", "assigned", "wait"]].sum().sort_index(); mm = k.groupby(level=0).cumsum(); k["exam_open"] = (mm.left_wait - mm.term) - (k.left_wait - k.term); k["wait_open"] = mm.wait - k.wait; p = V.panel2(g).merge(k[["exam_open", "wait_open"]].reset_index(), on=["x", "t"])
e = g[(g.x > 0) & (g.t >= 8040)].groupby(["x", "t"], as_index=False)[["term", "first", "rejections", "rce"]].sum(); lag = V.ahead(e.assign(t=e.t + 4), "x", ["term", "first", "rejections", "rce"]).add_prefix("L").reset_index(); p = p.merge(lag, on=["x", "t"], how="left").fillna(0)
W = {"planned": (), "opening stock": ("exam_open", "wait_open"), "opening stock and year before": ("exam_open", "wait_open", "Lterm4", "Lfirst4", "Lrejections4", "Lrce4"), "same quarter": ("exam_open", "wait_open", "rejections", "rce", "first")}; O["caseload"] = {}
for nm, ex in W.items():
    for y in ("term4", "first4", "rejections4", "rce4"):
        z = p.z.values; r = T.iv(p[y].values.astype(float), p.considered.values.astype(float), z * p.decided.values, [p.decided.values, p.plain.values, z * (p.decided.values + p.plain.values)] + [p[v].values.astype(float) for v in ex], np.ones(len(p)), [codes(p.x, p.half), codes(p.au, p.t)], p.x.values); O["caseload"][nm + " " + y] = r; say(T.line(nm + " " + y, r))
say("7. art units: other weights")
a = U.table(); A = U.era(a, 2015, 2024); K = A.join(U.era(a, 2010, 2012)[["velocity", "in_exam", "examiners"]].add_suffix("_before"), how="inner"); K["gain"] = K.velocity - K.velocity_before; O["weights"] = {}
for nm, w in (("equal", np.ones(len(K))), ("earlier applications in examination", K.in_exam_before.values), ("earlier examiners", K.examiners_before.values)): r = T.iv(K.gain.values / 100, K.use.values / 10, K.use.values / 10, [], w, [codes(K.index.str[:2])], np.arange(len(K)), N=len(K)); O["weights"][nm] = r; say(T.line(nm, r))
v = []
for t in sorted(set(K.index.str[:2])): d = K[K.index.str[:2] != t]; v.append(T.iv(d.gain.values / 100, d.use.values / 10, d.use.values / 10, [], np.ones(len(d)), [codes(d.index.str[:2])], np.arange(len(d)), N=len(d)))
O["drop one center"] = [min(r["b"] for r in v), max(r["b"] for r in v)]; O["drop one center spans zero"] = bool(all(abs(r["b"]) < 1.96 * r["se"] for r in v)); say(O["drop one center"]); say(O["drop one center spans zero"])
json.dump(O, open(R + "afcp43_review.json", "w"), indent=1, default=float); open(R + "afcp43_review.txt", "w").write("\n".join(L) + "\n"); print("FINISHED")

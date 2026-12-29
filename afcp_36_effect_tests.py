#!/usr/bin/env python3
"""
afcp_36_effect_tests.py -- AFCP effectiveness test, step 2 of 2: does considering a pilot request bring more applications to final resolution than declining it?

LOCKED DESIGN (fixed 2026-12-27, before afcp35_cells.csv.gz existed). Known beforehand: how the first round ended for considered and declined requests (50 and 88 percent RCE), the results of the
paper, and a check of examiners' decisions that did not look at endings. Any change after the first run is to be marked AMENDED here.
OUTCOME   Primary: closed 365 days after the response, that is allowed or abandoned and not reopened. Always also shown apart: allowed, abandoned. Secondary: 730 days, office actions and RCEs in 730 days.
HABIT     z = the examiner's share of decided requests (considered, declined, improper) that were considered, measured in the OTHER half of the quarters (alternate quarters, 2015 to December 14, 2024).
          Examiners need 10 or more decided requests in each half.
TEST A    Decided requests. Considered, instrumented by z; art unit x period effects, earlier RCE, applicant size.
TEST B    Main. Decided requests and plain responses (no request) of the same examiners. Considered, instrumented by z x request; examiner x half effects, which remove an examiner's general
          leniency; art unit x period x request effects; earlier RCE and size, each apart for requests. It assumes that leniency works equally on both kinds of response.
CHECK     z on plain responses with the effects of A. PASS if the 95 percent interval holds zero or the estimate is under a quarter of the reduced form of A. A failure means that examiners who consider more
          also close more in general: it is reported as a finding, A is then not used, and B stands alone.
SELECTION z on the share of responses that carry a request. Reported, because applicants may learn an examiner's habit.
RULE 1    "Considering raises (lowers) final resolution" only if B is above (below) zero at 95 percent, and A agrees unless the check failed. If B's interval lies inside -3 to +3 points: "makes little difference".
          Otherwise: "not shown". The same rule for allowed and for abandoned.
RULE 2    Technology centers: B in each of eight. Centers "differ" only if a chi-square test of equal effects has p < .05. Single centers use Holm's correction.
TEST C    End of the pilot. Exposure = considered requests per final rejection of the examiner, July (Y-3) to December (Y-2), 30 or more rejections. Change in the share closed 365 days after the rejection,
          January to May of Y against Y-1, on exposure, with art unit effects. Y = 2025; the same for 2018 to 2024.
RULE 3    C "agrees" if for 2025 it has the opposite sign of B, excludes zero, and is larger in size than every earlier year. Otherwise "no support". It can find only large effects, and chance in the measured exposure pulls it toward zero.
TEST D    Michael's hypothesis: units moved toward one another over time. For the share considered, and the share closed at 365 days among considered requests: spread between technology centers, between art
          units in a center, and between examiners in an art unit, net of chance, as the covariance of the unit's rates in two halves of each year. Change in the standard deviation, 2015-17 to 2022-24, 400 bootstrap
          draws of units. Return to the mean of art units: rate in 2022-24 on the rate in 2015-17, both within center, the latter instrumented by its other half so that chance does not count.
RULE 4    "Converged" only if the fall in the standard deviation excludes zero. TEST D2: B for 2015-17 against 2022-24; "the effect faded" only if the difference excludes zero.
          No result here can show that convergence ended the pilot. The record names no manager; the art unit stands in for one.
All standard errors are clustered by examiner. Percentage points throughout.
AMENDED 2026-12-27, after the lock and before any result was seen: the fixed effects are now solved by conjugate gradients. The first method stopped at its limit of steps before it had settled. Same estimator,
          same samples, same rules.
RUN   python afcp_36_effect_tests.py --selftest     simulated data in which lenient examiners also consider more
      python afcp_36_effect_tests.py                writes afcp_out/afcp36_effects.txt and .json
      python afcp_36_effect_tests.py --recode       same tests on afcp35r_cells.csv.gz, in which codes that undo an ending no longer count as one (added 2026-12-28, after the first
                                                    results were known; rules unchanged); writes afcp36r_effects.txt and .json. The article uses these.
ASCII. Needs numpy and pandas.
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "afcp_out") + os.sep; TC = (16, 17, 21, 24, 26, 28, 36, 37); L = []; O = {}


def say(s=""): print(s, flush=True); L.append(str(s))


def codes(*k):
    c = np.zeros(len(k[0]), dtype="int64")
    for v in k: f = pd.factorize(np.asarray(v))[0].astype("int64"); c = pd.factorize(c * (f.max() + 1) + f)[0].astype("int64")
    return c


def demean(X, w, fes, tol=1e-10, most=5000):
    """Exact weighted least-squares residuals on one or two sets of fixed effects. With two, the first is eliminated and the second solved by conjugate gradients."""
    X = X.astype(float).copy(); a = fes[0]; da = np.bincount(a, w)
    if len(fes) == 1:
        for j in range(X.shape[1]): X[:, j] -= (np.bincount(a, w * X[:, j]) / da)[a]
        return X
    b = fes[1]; db = np.bincount(b, w); out = lambda v: v - (np.bincount(a, w * v) / da)[a]; back = lambda v: np.bincount(b, w * v, minlength=len(db))
    for j in range(X.shape[1]):
        y = out(X[:, j]); r = back(y); g = np.zeros(len(db)); size = np.sqrt((r * r / db).sum()); z = r / db; p = z.copy(); rz = r @ z
        for _ in range(most):
            if size == 0 or np.sqrt((r * r / db).sum()) <= tol * max(size, np.sqrt((w * y * y).sum())): break
            q = back(out(p[b])); step = rz / (p @ q); g += step * p; r -= step * q; z = r / db; new = r @ z; p = z + new / rz * p; rz = new
        else: raise SystemExit("fixed effects did not converge")
        X[:, j] = y - out(g[b])
    return X


def iv(y, x, z, ctl, w, fes, cl, N=None):
    """Just-identified weighted IV with fixed effects; returns 100 x (b, se), first stage, reduced form (100 x), n. x = z gives OLS.
    Standard errors are clustered and corrected for the number of fixed effects (N observations, the sum of w unless given)."""
    M = demean(np.column_stack([y, x, z] + list(ctl)), w, fes); s = np.sqrt(w)[:, None]; Y = M[:, :3] * s; C = M[:, 3:] * s; Y = Y - C @ np.linalg.lstsq(C, Y, rcond=None)[0] if C.shape[1] else Y; q = np.sqrt(w)
    y, x, z = Y.T; g = pd.factorize(cl)[0]; G = g.max() + 1; N = N or w.sum(); used = sum(len(np.unique(v)) for v in fes) + len(ctl); f = G / (G - 1) * N / max(N - used, 1); se = lambda u, d: np.sqrt(f * (np.bincount(g, z * u) ** 2).sum()) / abs(d); zx, zz = z @ x, z @ z; b = z @ y / zx; p = zx / zz; r = z @ y / zz
    return dict(b=100 * b, se=100 * se(y - b * x, zx), first=p, first_t=p / max(se(x - p * z, zz), 1e-12), rf=100 * r, rf_se=100 * se(y - r * z, zz), n=int(w.sum()), examiners=int(G))


def line(k, r): return "  %-34s %+7.2f (%.2f)  95%% %+6.2f to %+6.2f   n %9d" % (k, r["b"], r["se"], r["b"] - 1.96 * r["se"], r["b"] + 1.96 * r["se"], r["n"])


def verdict(r):
    lo, hi = r["b"] - 1.96 * r["se"], r["b"] + 1.96 * r["se"]; return "raises" if lo > 0 and not hi < 3 else "lowers" if hi < 0 and not lo > -3 else "makes little difference" if lo > -3 and hi < 3 else "raises" if lo > 0 else "lowers" if hi < 0 else "not shown"


def norm_p(t):
    from math import erfc, sqrt
    return erfc(abs(t) / sqrt(2))


def chi_p(q, k):
    """Upper tail of the chi-square distribution, by simulation-free series (regularized gamma)."""
    from math import exp, lgamma, log
    a, x = k / 2, q / 2
    if x <= 0: return 1.0
    t = s = 1 / a; i = 0
    while t > s * 1e-14 and i < 10000: i += 1; t *= x / (a + i); s += t
    return max(0.0, 1 - s * exp(-x + a * log(x) - lgamma(a)))


def prepare(c):
    c = c[(c.x > 0) & c.au.notna()].copy(); c["year"] = c.period // 10; p = c.period % 10; c["q"] = np.select([p == 1, p <= 3, p == 4], [0, 1, 2], 3); c["half"] = (c.year + c.q) % 2; c["tc"] = pd.to_numeric(c.au.astype(str).str[:2], errors="coerce").fillna(0).astype(int)
    c["live"] = (c.year >= 2015) & (c.period <= 20245)
    for h in (365, 730): c["cls%d" % h] = c["alw%d" % h] + c["aba%d" % h]; c["fcls%d" % h] = c["falw%d" % h] + c["faba%d" % h]
    return c


def habit(c, least=10):
    d = c[c.live & c.kind.isin([1, 2, 3])]; a = d.groupby(["x", "half"]).n.sum().unstack(fill_value=0); k = d[d.kind == 1].groupby(["x", "half"]).n.sum().unstack(fill_value=0).reindex(index=a.index, columns=[0, 1], fill_value=0); a = a.reindex(columns=[0, 1], fill_value=0)
    ok = (a >= least).all(axis=1); r = (k / a)[ok]; return pd.concat([pd.DataFrame({"x": r.index, "half": h, "z": r[1 - h].values}) for h in (0, 1)])          # the habit seen in the other half


def sample(c, hab, kinds, last):
    s = c[c.live & c.kind.isin(kinds) & (c.period <= last)].merge(hab, on=["x", "half"]); s["req"] = (s.kind != 0).astype(int); s["con"] = (s.kind == 1).astype(int); return s


def testA(s, y):
    s = s[s.req == 1]; w = s.n.values.astype(float); return iv(s[y].values / w, s.con.values, s.z.values, [s.later.values, s.small.values], w, [codes(s.au, s.period)], s.x.values)


def testB(s, y):
    w = s.n.values.astype(float); q = s.req.values; return iv(s[y].values / w, s.con.values, s.z.values * q, [s.later.values, s.small.values, s.later.values * q, s.small.values * q], w, [codes(s.x, s.half), codes(s.au, s.period, q)], s.x.values)


def check(s, y):
    s = s[s.req == 0]; w = s.n.values.astype(float); return iv(s[y].values / w, s.z.values, s.z.values, [s.later.values, s.small.values], w, [codes(s.au, s.period)], s.x.values)


def testC(c, Y):
    e = c[((c.year == Y - 3) & (c.q >= 2)) | (c.year == Y - 2)]; a = e.groupby("x").n.sum(); k = e[e.kind == 1].groupby("x").n.sum().reindex(a.index, fill_value=0); ex = (k / a)[a >= 30]
    d = c[(c.period % 10 <= 2) & c.year.isin([Y - 1, Y]) & c.x.isin(ex.index)]; g = d.groupby(["x", "year"])[["n", "fcls365", "falw365", "faba365"]].sum().unstack(fill_value=0); g = g[(g["n"][Y] >= 5) & (g["n"][Y - 1] >= 5)]
    au = d.groupby(["x", "au"]).n.sum().reset_index().sort_values("n").drop_duplicates("x", keep="last").set_index("x").au.reindex(g.index); n1, n0 = g["n"][Y], g["n"][Y - 1]; w = (n1 * n0 / (n1 + n0)).values; z = ex.reindex(g.index).values
    return {y: dict(iv((g[y][Y] / n1 - g[y][Y - 1] / n0).values, z, z, [], w, [codes(au)], g.index.values, N=len(g)), n=int(n1.sum())) for y in ("fcls365", "falw365", "faba365")}


def spread(c, num, den, rng=None):
    """SD between units net of chance, by level, from the covariance of a unit's rates in the two halves of each year. c holds columns num and den."""
    out = {}
    for lev, unit, group in (("technology centers", "tc", None), ("art units in a center", "au", "tc"), ("examiners in an art unit", "xa", "au")):
        g = c.groupby(["year", unit, "half"], sort=False)[[num, den]].sum().unstack(fill_value=0); a, b = g[den][0], g[den][1]; m = 5 if unit == "xa" else 50; g = g[(a >= m) & (b >= m)]; a, b = g[den][0].values, g[den][1].values; r0, r1 = g[num][0].values / a, g[num][1].values / b
        y = g.index.get_level_values(0).values; u = g.index.get_level_values(1); par = c.drop_duplicates(unit).set_index(unit)[group].reindex(u).values if group else np.zeros(len(u)); out[lev] = (y, u, par, r0, r1, (a + b).astype(float))
    return out


def sdera(z, era, pick=None):
    y, u, par, r0, r1, w = z; m = (y >= era[0]) & (y <= era[1]); k = codes(y, par) if len(y) else y; W = w.copy()
    if pick is not None: W = w * pick.reindex(u).fillna(0).values
    m &= W > 0; k = pd.factorize(k[m])[0]; W = W[m]; n = np.bincount(k); s = np.bincount(k, W); s2 = np.bincount(k, W * W); d = [v[m] - (np.bincount(k, W * v[m]) / s)[k] for v in (r0, r1)]; ok = n > 1; v = np.bincount(k, W * d[0] * d[1])[ok].sum(); f = (s - s2 / s)[ok].sum()
    return 100 * np.sqrt(max(v / f, 0)) if f > 0 else np.nan


def converge(c, num, den, draws=400, seed=1):
    z = spread(c, num, den); rng = np.random.default_rng(seed); res = {}
    for lev, v in z.items():
        E = [sdera(v, e) for e in ((2015, 2017), (2018, 2021), (2022, 2024))]; U = pd.Index(pd.unique(v[1])); B = []
        for _ in range(draws): pk = pd.Series(rng.multinomial(len(U), np.ones(len(U)) / len(U)), index=U); B.append(sdera(v, (2022, 2024), pk) - sdera(v, (2015, 2017), pk))
        lo, hi = np.nanpercentile(B, [2.5, 97.5]); res[lev] = dict(sd=E, change=E[2] - E[0], lo=lo, hi=hi, units=len(U), verdict="converged" if hi < 0 else "spread apart" if lo > 0 else "not shown"); say("  %-26s SD 2015-17 %5.1f, 2018-21 %5.1f, 2022-24 %5.1f   change %+5.1f (95%% %+5.1f to %+5.1f)  units %5d  %s" % (lev, *E, E[2] - E[0], lo, hi, len(U), res[lev]["verdict"]))
    e = c[c.year.between(2015, 2017)].groupby(["tc", "au", "half"])[[num, den]].sum().unstack(fill_value=0); t = c[c.year.between(2022, 2024)].groupby(["tc", "au"])[[num, den]].sum(); e = e[(e[den] >= 50).all(axis=1)]; t = t[t[den] >= 100]; ix = e.index.intersection(t.index); e, t = e.loc[ix], t.loc[ix]
    r = iv((t[num] / t[den]).values, (e[num][0] / e[den][0]).values, (e[num][1] / e[den][1]).values, [], t[den].values.astype(float), [codes(ix.get_level_values(0))], np.arange(len(ix)), N=len(ix)); res["persistence"] = dict(b=r["b"] / 100, se=r["se"] / 100, art_units=len(ix)); say("  art units, share of the 2015-17 distance from the center's mean that remains in 2022-24: %.2f (%.2f), %d art units" % (r["b"] / 100, r["se"] / 100, len(ix))); return res


def run(c, draws=400):
    c = prepare(c); hab = habit(c); NAME = {"cls": "closed", "alw": "allowed", "aba": "abandoned"}; say("examiners with a habit measured in both halves: %d" % hab.x.nunique()); s = sample(c, hab, [0, 1, 2, 3], 20245); s7 = sample(c, hab, [0, 1, 2, 3], 20236)
    d = s[s.req == 1]; raw = lambda k, y: 100 * d[d.kind == k][y].sum() / d[d.kind == k].n.sum(); say("\n0. BEFORE ANY ADJUSTMENT, decided requests, percent at 365 days: considered closed %.1f (allowed %.1f, abandoned %.1f); declined closed %.1f (allowed %.1f, abandoned %.1f)" % tuple(raw(k, y + "365") for k in (1, 2) for y in NAME)); O["raw"] = {str(k): {y: raw(k, y + "365") for y in NAME} for k in (1, 2)}
    say("   interview within 90 days: considered %.1f, declined %.1f; advisory action: %.1f, %.1f" % (raw(1, "itw"), raw(2, "itw"), raw(1, "adv"), raw(2, "adv")))
    say("\n1. EFFECT OF CONSIDERING A REQUEST, percentage points (standard error by examiner)"); O["A"], O["B"], O["check"] = {}, {}, {}
    for h, S in ((365, s), (730, s7)):
        for y, nm in NAME.items():
            k = "%s%d" % (y, h); a, b, p = testA(S, k), testB(S, k), check(S, k); O["A"][k], O["B"][k], O["check"][k] = a, b, p; ok = abs(p["b"]) < 1.96 * p["se"] or abs(p["b"]) < .25 * abs(a["rf"]); p["pass"] = bool(ok)
            say(line("A %s, %d days" % (nm, h), a)); say(line("B %s, %d days" % (nm, h), b)); say("    check, plain responses, per unit of habit %+.2f (%.2f); requests %+.2f (%.2f): %s" % (p["b"], p["se"], a["rf"], a["rf_se"], "PASS" if ok else "FAIL, lenient in general; A not used"))
            v = verdict(b); v = v if not ok or v in ("makes little difference", "not shown") or (a["b"] > 0) == (b["b"] > 0) and abs(a["b"]) > 1.96 * a["se"] else "not shown (A disagrees)"; O["B"][k]["verdict"] = v; say("    RULE 1: considering %s%s" % (v, "" if v.startswith(("not", "makes")) else " the share " + nm))
    say("  first stage: A %.2f (t %.0f), B %.2f (t %.0f)" % (O["A"]["cls365"]["first"], O["A"]["cls365"]["first_t"], O["B"]["cls365"]["first"], O["B"]["cls365"]["first_t"])); O["work"] = {}
    for y, nm in (("acts", "rejections in 730 days, x100"), ("rces", "RCEs in 730 days, x100")): O["work"][y] = testB(s7, y); say(line("B " + nm, O["work"][y]))
    w = s.n.values.astype(float); O["selection"] = iv(s.req.values, s.z.values, s.z.values, [s.later.values, s.small.values], w, [codes(s.au, s.period)], s.x.values); say(line("SELECTION, request per response", O["selection"]))
    say("\n2. BY TECHNOLOGY CENTER, test B at 365 days"); O["tc"] = {}
    for y, nm in NAME.items():
        k = y + "365"; T = {t: testB(s[s.tc == t], k) for t in TC if s.tc.eq(t).sum() > 500}; b = np.array([v["b"] for v in T.values()]); e = np.array([v["se"] for v in T.values()]); m = (b / e ** 2).sum() / (1 / e ** 2).sum(); q = (((b - m) / e) ** 2).sum(); p = np.array([norm_p(v) for v in b / e]); o = np.argsort(p); adj = np.empty(len(p)); adj[o] = np.minimum(np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))), 1)
        for (t, r), a in zip(T.items(), adj): r["holm_p"] = float(a); say(line("%s, center %d00" % (nm, t), r) + "   Holm p %.3f" % a)
        pj = chi_p(q, len(b) - 1); O["tc"][k] = dict({str(t): r for t, r in T.items()}, joint_p=pj); say("  RULE 2, %s: equal effects p = %.4f, centers %s" % (nm, pj, "differ" if pj < .05 else "not shown to differ"))
    say("\n3. END OF THE PILOT, change per considered request per rejection"); O["C"] = {str(Y): testC(c, Y) for Y in range(2018, 2026)}
    for Y in range(2018, 2026): r = O["C"][str(Y)]; say("  %d  closed %+6.2f (%.2f)  allowed %+6.2f (%.2f)  abandoned %+6.2f (%.2f)  n %d" % (Y, *[v for y in ("fcls365", "falw365", "faba365") for v in (r[y]["b"], r[y]["se"])], r["fcls365"]["n"]))
    for f, k in (("fcls365", "cls365"), ("falw365", "alw365"), ("faba365", "aba365")): r = O["C"]["2025"][f]; good = r["b"] * O["B"][k]["b"] < 0 and abs(r["b"]) > 1.96 * r["se"] and abs(r["b"]) > max(abs(O["C"][str(Y)][f]["b"]) for Y in range(2018, 2025)); O["C"][f + "_rule"] = "agrees" if good else "no support"; say("  RULE 3, %s: %s" % (NAME[k[:3]], O["C"][f + "_rule"]))
    d = c[c.live & c.kind.isin([1, 2, 3]) & c.tc.isin(TC)].copy(); d["xa"] = d.x.astype(str) + "_" + d.au.astype(str); d["one"] = d.n * (d.kind == 1); say("\n4. DID UNITS MOVE TOWARD ONE ANOTHER?\n share of decided requests considered"); O["D"] = {"considered": converge(d, "one", "n", draws)}; g = d[d.kind == 1]; say(" share of considered requests closed at 365 days"); O["D"]["closed"] = converge(g, "cls365", "n", draws)
    say("\n5. DID THE EFFECT FADE? test B, closed at 365 days"); E = {n: testB(s[s.year.between(*v)], "cls365") for n, v in (("2015-17", (2015, 2017)), ("2018-21", (2018, 2021)), ("2022-24", (2022, 2024)))}; [say(line(n, r)) for n, r in E.items()]; a, b = E["2015-17"], E["2022-24"]; df, se = b["b"] - a["b"], np.hypot(a["se"], b["se"]); O["era"] = dict(E, change=df, change_se=se); say("  change %+.2f (%.2f): %s" % (df, se, "the effect faded" if abs(df) > 1.96 * se and abs(b["b"]) < abs(a["b"]) else "fading not shown"))


def simulate(effect, lenient, seed, X=700, much=1):
    """Examiners differ in habit; lenient ones consider more and close more of everything. Cases also differ in ease, which moves both the decision and the ending."""
    g = np.random.default_rng(seed); h = g.uniform(.05, .95, X); au = g.integers(0, 60, X); tc = np.array(TC)[au % 8]; rows = []; le = lenient * (h - .5) + g.normal(0, .03, X)
    for y in range(2012, 2026):
        for p in (1, 2, 3, 4, 5, 6):
            k = g.poisson(much * {1: 3, 2: 2, 3: 1, 4: 3, 5: 2.5, 6: .5}[p], X); x = np.repeat(np.arange(X), k); m = len(x); ease = g.uniform(size=m); live = (y >= 2015) and y * 10 + p <= 20245; u = g.uniform(size=m); req = live & (u < .4); non = u > .85; con = req & (ease * .4 + .8 * h[x] - .1 > g.uniform(0, .9, m)); pr = np.clip(.25 + .3 * ease + le[x] + effect * con, .01, .97); cl = g.uniform(size=m) < pr; al = cl & (g.uniform(size=m) < .7)
            rows.append(pd.DataFrame({"x": x + 1, "au": (tc[x] * 100 + au[x]).astype(str), "period": y * 10 + p, "kind": np.where(con, 1, np.where(req, 2, np.where(non, 5, 0))), "later": g.integers(0, 2, m), "small": g.integers(0, 2, m), "n": 1, "alw365": al, "aba365": cl & ~al}))
    c = pd.concat(rows); [c.__setitem__(a % (o, k), c[o + "365"]) for a in ("%s%d", "f%s%d") for o in ("alw", "aba") for k in (365, 730, 1095) if not (a % (o, k)) == o + "365"]
    for v in ("acts", "rces", "itw", "adv"): c[v] = 0
    return c.groupby(["x", "au", "period", "kind", "later", "small"]).sum().astype(int).reset_index()


def selftest(draws=20):
    ok = True
    for eff, le in ((.10, .15), (0.0, .15), (.10, 0.0)):
        V = []
        for sd in range(draws): c = prepare(simulate(eff, le, sd)); s = sample(c, habit(c), [0, 1, 2, 3], 20245); a, b, p = testA(s, "cls365"), testB(s, "cls365"), check(s, "cls365"); V.append((a["b"], b["b"], b["se"], p["b"]))
        W = [testC(prepare(simulate(eff, le, 100 + sd, much=4)), 2025)["fcls365"] for sd in range(4)]; r = np.mean([w["b"] for w in W]); rs = np.sqrt(np.mean([w["se"] ** 2 for w in W]) / 4)
        V = np.array(V); A, B, S, K = V.mean(0); sd = V[:, 1].std(ddof=1); hit = (np.abs(V[:, 1] - 100 * eff) < 1.96 * V[:, 2]).mean(); e = 3 * sd / np.sqrt(draws); good = abs(B - 100 * eff) < e and .7 < S / sd < 1.5 and hit >= .8 and (abs(A - 100 * eff) > 5) == (le > 0) and (abs(K) > 5) == (le > 0) and abs(r + 100 * eff) < 3.5 * rs; ok &= bool(good)
        print("  true effect %+5.1f, leniency %.2f, %d draws: A %+6.2f, B %+6.2f (spread %.2f, standard error %.2f, covers %.2f), check %+6.2f, end of pilot %+6.2f (%.2f)  %s" % (100 * eff, le, draws, A, B, sd, S, hit, K, r, rs, "ok" if good else "WRONG"), flush=True)
    # spread: units that converge by construction, and units that do not
    for shrink in (.4, 1.0):
        g = np.random.default_rng(3); Z = []
        for au in range(160):
            u, tc = g.normal(0, .15), TC[au % 8]
            for y in range(2015, 2025): m = .5 + u * (1 + (shrink - 1) * (y - 2015) / 9); n = g.poisson(90, 2); Z += [(tc, "%d%03d" % (tc, au), "e%d_%d" % (au, h // 9), y, h, n[h], g.binomial(n[h], np.clip(m, 0, 1))) for h in (0, 1)]
        d = pd.DataFrame(Z, columns=["tc", "au", "xa", "year", "half", "n", "one"]); v = spread(d, "one", "n")["art units in a center"]; a, b = sdera(v, (2015, 2017)), sdera(v, (2022, 2024)); good = abs(a - 15 * (1 + (shrink - 1) / 9)) < 2.5 and abs(b - 15 * (1 + (shrink - 1) * 8 / 9)) < 2.5; ok &= bool(good); print("  spread, true 2015-17 %.1f and 2022-24 %.1f: found %.1f and %.1f  %s" % (15 * (1 + (shrink - 1) / 9), 15 * (1 + (shrink - 1) * 8 / 9), a, b, "ok" if good else "WRONG"))
    ok &= abs(chi_p(14.067, 7) - .05) < 1e-3; print("SELF-TEST 36", "PASS" if ok else "FAIL"); return ok


def main():
    p = argparse.ArgumentParser(); p.add_argument("--selftest", action="store_true"); p.add_argument("--recode", action="store_true"); p.add_argument("--dry", action="store_true", help="run every step on simulated data; writes nothing"); a = p.parse_args()
    if not selftest(): sys.exit("self-test failed")
    if a.selftest: return
    if a.dry: run(simulate(.10, .15, 5, much=4), 40); json.dumps(O); print("DRY RUN ON SIMULATED DATA; nothing written"); return
    c = pd.read_csv(R + ("afcp35r_cells.csv.gz" if a.recode else "afcp35_cells.csv.gz"), dtype={"au": str}); say("AFCP 36: effectiveness tests. cells %d, final rejections %d, considered %d, declined %d" % (len(c), c.n.sum(), c[c.kind == 1].n.sum(), c[c.kind == 2].n.sum())); run(c); say("\nFINISHED")
    open(R + ("afcp36r" if a.recode else "afcp36") + "_effects.txt", "w").write("\n".join(L) + "\n"); json.dump(O, open(R + ("afcp36r" if a.recode else "afcp36") + "_effects.json", "w"), indent=1)


if __name__ == "__main__": main()

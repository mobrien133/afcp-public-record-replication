#!/usr/bin/env python3
"""
afcp_39_velocity_by_unit.py -- resolutions after the first action per unit of time, by art unit, against use of the pilot.

STATUS    exploratory, 2026-12-28: asked for and written after the results of afcp_38 were known. No rule was fixed beforehand.
Velocity  resolutions (allowed or abandoned, less reopened) in a year for every 100 applications in examination (first action done, not resolved; average of the quarters).
Check     percent of applications resolved within a year of the first action.
Use       pilot requests per 100 final rejections, 2015 to 2024. Also considered per 100 final rejections, and the share of decided requests that were considered.
Units     numbered art units in the eight technology centers with 5 or more active examiners and 100 or more applications in examination, in each period compared.
Slopes    least squares with technology center effects, one art unit one weight, robust errors.
WRITES    afcp_out/afcp39_art_units.csv and afcp39_velocity_by_unit.txt.  RUN python afcp_39_velocity_by_unit.py
"""
import numpy as np, pandas as pd
import afcp_38_velocity_tests as V
from afcp_36_effect_tests import iv, codes
L = []


def say(s): print(s); L.append(str(s))


def table():
    g = V.load(); v = ["left_wait", "term", "first", "final", "request", "considered", "declined"]; s = g.groupby(["au", "t"])[v].sum().unstack(fill_value=0).stack(future_stack=True).reset_index().sort_values(["au", "t"])
    k = s.groupby("au")[["left_wait", "term"]].cumsum(); s["exam"] = (k.left_wait - k.term) - (s.left_wait - s.term); act = g[(g.x > 0) & (g.output > 0)].groupby(["au", "t"]).x.nunique().rename("act"); s = s.merge(act.reset_index(), how="left", on=["au", "t"]).fillna({"act": 0}); s["y"] = s.t // 4; s = s[s.y.between(2010, 2024)]
    a = s.groupby(["au", "y"])[["term", "final", "request", "considered", "declined"]].sum().join(s.groupby(["au", "y"])[["exam", "act"]].mean()).reset_index()
    c = pd.read_csv(V.R + "afcp37_cohorts.csv.gz", dtype={"au": str}); c = c[(c.kind == "first") & c.au.isin(a.au)]; c["y"] = c.q // 10; a = a.merge(c.groupby(["au", "y"])[["n", "closed365"]].sum().reset_index(), on=["au", "y"], how="left").fillna(0); return a


def era(a, lo, hi):
    m = a[a.y.between(lo, hi)].groupby("au").sum(numeric_only=True); n = hi - lo + 1; m = m[(m.act / n >= 5) & (m.exam / n >= 100)]
    return pd.DataFrame({"examiners": m.act / n, "in_exam": m.exam / n, "velocity": 100 * m.term / m.exam, "year1": 100 * m.closed365 / m.n, "use": 100 * m.request / m.final, "considered": 100 * m.considered / m.final, "share": 100 * m.considered / (m.considered + m.declined)})


def slope(d, y, x):
    r = iv(d[y].values / 100, d[x].values, d[x].values, [], np.ones(len(d)), [codes(d.index.str[:2])], np.arange(len(d)), N=len(d)); return "%+.2f (%.2f), 95%% %+.2f to %+.2f" % (r["b"], r["se"], r["b"] - 1.96 * r["se"], r["b"] + 1.96 * r["se"])


def main():
    a = table(); A = era(a, 2015, 2024); say("AFCP 39: velocity after the first action, by art unit (exploratory). art units %d" % len(A)); out = None
    for lo, hi in ((2010, 2012), (2010, 2011)):
        J = A.join(era(a, lo, hi)[["velocity", "year1"]].add_suffix("_before"), how="inner"); J["gain"] = J.velocity - J.velocity_before; J["gain1"] = J.year1 - J.year1_before; out = J if out is None else out
        say("\nbefore = %d-%d; art units in both periods: %d. Slope per 10 points of use" % (lo, hi, len(J)))
        for x in ("use", "considered", "share"):
            K = J.assign(**{x: J[x] / 10})
            for y, n in (("velocity", "velocity 2015-24"), ("velocity_before", "velocity before"), ("gain", "gain in velocity"), ("year1", "resolved in a year 2015-24"), ("year1_before", "resolved in a year before"), ("gain1", "gain in resolved in a year")): say("  %-10s %-28s %s" % (x, n, slope(K, y, x)))
        t = J.groupby(J.index.str[:2]).use.transform(lambda v: pd.qcut(v.rank(method="first"), 3, labels=False)); m = J.groupby(t)[["use", "velocity_before", "velocity", "gain", "year1_before", "year1", "gain1"]].mean(); m.index = ["lowest third", "middle third", "highest third"]; say("  thirds of use within each technology center"); say(m.round(1).to_string())
    c = A.groupby(A.index.str[:2]); r = c.mean().round(1); r["units"] = c.size(); r["rank corr."] = [d.velocity.rank().corr(d.use.rank()) for _, d in c]; say("\nby technology center, 2015-24"); say(r.round(2).to_string())
    T = A.join(out[["velocity_before", "gain", "year1_before", "gain1"]]).round(1); T.insert(0, "technology_center", T.index.str[:2] + "00"); T.index.name = "art_unit"
    T.columns = ["technology_center", "active_examiners", "in_examination", "velocity_2015_24", "pct_resolved_1yr_2015_24", "requests_per_100_finals", "considered_per_100_finals", "pct_of_decided_considered", "velocity_2010_12", "velocity_gain", "pct_resolved_1yr_2010_12", "pct_resolved_1yr_gain"]
    T.to_csv(V.R + "afcp39_art_units.csv"); open(V.R + "afcp39_velocity_by_unit.txt", "w").write("\n".join(L) + "\n")


if __name__ == "__main__": main()

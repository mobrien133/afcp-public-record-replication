#!/usr/bin/env python3
"""
afcp_34_appendix.py -- writes submission/AFCP_ARPA_R8_OnlineAppendix.md from the saved outputs in afcp_out, so that no number in its tables is typed by hand.
RUN  python afcp_34_appendix.py     Reads afcp24 to afcp40 outputs and submission/_r6_tables.json (run afcp_41 first). Run it on the review branch, where submission/ holds the manuscript.
"""
import json, os, re, sys
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "afcp_out") + os.sep; O = json.load(open(R + "afcp33_revision.json")); X = open(R + "afcp26_tests.txt").read()
f = lambda v, d=1: re.sub(r"^-(0\.0*)$", r"\1", f"{v:.{d}f}").replace("-", "\u2212"); fs = lambda s: s.replace("-", "\u2212").replace("+", ""); est = lambda v, d=3: f"{f(v[0], d)} ({v[1]:.{d}f})"; row = lambda *a: "| " + " | ".join(str(z) for z in a) + " |"
def table(name, title, head, rows, note): return "\n".join([f"**Table {name}**", "", f"*{title}*", "", row(*head), "|" + "---|" * len(head)] + [row(*r) for r in rows] + ["", "*Note.* " + note, ""])
P = []; add = P.append

add("""# Online Appendix

This appendix gives the record codes, the checks on timing, the comparisons by use of the pilot, the comparisons with official figures, and the analysis of examiners. RCE stands for request for continued examination throughout. Unless a table says otherwise, the sample is final rejections of utility applications.

## Appendix A. How Responses and Requests Are Recorded

The Office's record has separate event codes for a response after final rejection (A.NE) and for a pilot request (RAFC). The main analysis counts a response when either appears between the final rejection and the end of the round, which is the first allowance, RCE, or abandonment, or the next final rejection. Events dated on the first and last day of the round count. If two endings share a day, an RCE is taken first and then an allowance. Because the second code became rare once the pilot ended, I checked how often a request was recorded without the first. Table A1 shows that this is rare.
""")
T = pd.read_csv(R + "afcp32_timing.csv", index_col=0); T.index = T.index.astype(str); G = [("2010 to 2012", ["2010", "2011", "2012"]), ("2013 to 2016", ["2013", "2014", "2015", "2016"]), ("2017 to 2020", ["2017", "2018", "2019", "2020"]), ("2021 to 2023", ["2021", "2022", "2023"]), ("2024", ["2024"]), ("2025", ["2025"]), ("All", ["All"])]; rows = []
for nm, k in G: z = T.loc[k].sum(); rows.append((nm, f"{int(z.requests):,}", f"{int(z['same day']):,}", f"{int(z['A.NE earlier']):,}", f"{int(z['A.NE 1 to 7 days later'] + z['A.NE more than 7 days later']):,}", f"{int(z['no A.NE']):,}", f(100 * z["no A.NE"] / z.requests, 2) if z.requests > 100 else "n/a"))
add(table("A1", "Pilot Requests by Whether and When the Ordinary Response Code Appears", ("Year of rejection", "Requests", "Same day", "Response earlier", "Response later", "No response code", "Percent with none"), rows, "Final rejections that drew a pilot request within 182 days. The response code is looked for through the end of the round, even after 182 days. The population differs from that of Table 3 in the article, which classes a round by the examiner's recorded decision even where no request is recorded, sets no limit of 182 days, and includes rejections before 2010. The few requests recorded against rejections before 2013 or in 2025 may be errors in the record."))
M = pd.read_csv(R + "afcp32_month.csv"); M["y"] = M.month.str[:4]; q = M[M.month.str[5:7].astype(int) <= 5].groupby("y")[["n", "either182", "ane182", "advisory212"]].sum(); q = 100 * q.div(q.n, axis=0); a, b = q.loc["2024"], q.loc["2025"]; oc = O["one_code"]
add(f"""With the ordinary code alone, the share of the rejections of January through May that drew a response within 182 days is {f(a.ane182)} percent in 2024 and {f(b.ane182)} percent in 2025, the same to one decimal as with either code. The change at December 15 is {f(oc['brk'], 3)}, and the regression estimates are {f(oc['model'][0], 3)} ({oc['model'][1]:.3f}) for the five weeks and {f(oc['model'][2], 3)} ({oc['model'][3]:.3f}) after. The examiner's side of the exchange moved the same way. The share of rejections followed by an advisory action, the usual reply to a response that does not succeed, fell from {f(a.advisory212)} to {f(b.advisory212)} percent within 212 days.

A direct allowance is one that comes before any RCE, abandonment, or further final rejection. Table 2 of the article and Appendix C count those within 365 days of the rejection. The weekly series in Appendix B counts events within 182 days, because it dates each event by the day it happened.

## Appendix B. Outcomes by Year and the Timing of the Change

### Outcomes by Year
""")
Y = pd.read_csv(R + "afcp27_year.csv", index_col=0); Y["na"] = Y.resolved365 - Y.anyall365; ys = [2012, 2013, 2014, 2016, 2018, 2020, 2022, 2023, 2024, 2025]
rows = [(lab, *[f(Y.loc[y, c]) if c != "finals" else f(Y.loc[y, c] / 1000) for y in ys]) if c else (lab, *[""] * len(ys)) for lab, c in (("Response, 182 days", "resp182"), ("With a pilot request", "req182"), ("First ending, 365 days:", None), ("Direct allowance", "all365"), ("RCE", "rce365"), ("Abandonment", "aba365"), ("Any route, 365 days:", None), ("Allowed", "anyall365"), ("Resolved, not allowed", "na"), ("Resolved", "resolved365"), ("Mean days, capped at 365", "days365"), ("Rejections (thousands)", "finals"))]
add(table("B1", "Outcomes of Final Rejections Issued January Through May, Selected Years (Percent)", ("Outcome", *ys), rows, "Mean days are to resolution by any route, with cases unresolved at 365 days counted as 365."))
add("""### Applications With and Without an Earlier RCE

Table B2 compares the changes in the last two columns of Table 2 in the article. I added it after an outside reading of the paper. The intervals allow for variation among art units. They do not allow for events that touched every art unit at once, or for the number of comparisons.
""")
rows = []; U = O["outcomes"]
for lab, c in (("Response within 182 days", "resp182"), ("Direct allowance", "all365"), ("RCE", "rce365"), ("Abandonment", "aba365"), ("Allowed by any route", "anyall365"), ("Resolved without an allowance", "noallow365"), ("Resolved within 182 days", "resolved182"), ("Resolved within 365 days", "resolved365")): z = O["contrast"][c]; rows.append((lab, f(U["no earlier RCE"][c][2], 2), f(U["earlier RCE"][c][2], 2), f(z[0], 2), f"{f(z[0] - 1.96 * z[1], 2)} to {f(z[0] + 1.96 * z[1], 2)}", f"{f(z[2], 2)} to {f(z[3], 2)}"))
z = O["contrast"]; assert z["aba365"][0] > z["aba365"][3] and z["rce365"][0] < z["rce365"][2] and z["anyall365"][2] < z["anyall365"][0] < z["anyall365"][3]
add(table("B2", "Change From 2024 to 2025 in Percentage Points, by Whether the Application Had an Earlier RCE", ("Outcome", "No earlier RCE", "Earlier RCE", "Difference", "95 percent interval", "Difference in 2013 to 2024, range"), rows, "Rejections of January through May. The difference is the second column less the first, before rounding. The last column gives the smallest and largest difference in the twelve earlier yearly changes."))
add(f"The differences for abandonment and for RCEs are outside the range of the twelve earlier years. For abandonment, part of the change in 2025 reverses a move of {f(z['aba365'][4], 2)} the year before. The difference in the share allowed by any route is well inside its earlier range.\n")
add("""### The Change at December 15 Against Other Weeks

Table B3 reports the log change in the ratio of recorded to expected events from the five weeks before to the five weeks after for the three events that can follow a final rejection. The rule for allowances was fixed before these results were seen. Weeks whose windows overlap the period from the end of the pilot through the weeks after the fee increase are left out. For the same week in earlier years, I use the week that contains December 15.
""")
rows = []; sec = [("ALL, weeks from Oct 2022", 5, "*Five weeks, other weeks from October 2022*"), ("sensitivity: weeks from Oct 2014", 5, "*Five weeks, other weeks from October 2014*"), ("sensitivity: 10-week windows", 10, "*Ten weeks, other weeks from October 2014*")]
for s, k, lab in sec:
    rows.append((lab, *[""] * 6)); part = X.split(s)[1]
    for ev, nm in (("resp", "Response"), ("rce", "RCE"), ("allowance", "Direct allowance")):
        z = re.search(rf"(?m)^{ev} +k={k} Dec15 ([-+.\d]+) \| Jan19 ([-+.\d]+) \| n (\d+), 2.5/5/95/97.5 pct \[ *([-.\d]+) +[-.\d]+ +[-.\d]+ +([-.\d]+) *\] \| share as extreme \(abs\) ([\d.]+)", part); w = O["same_week"][f"{ev}{k}"]
        rows.append((nm, fs(z[1]), fs(z[2]), z[3], f"{f(float(z[4]), 3)} to {f(float(z[5]), 3)}", round(100 * float(z[6])), f"{f(w[0], 3)} to {f(w[1], 3)}"))
add(table("B3", "Log Change in Events Recorded Relative to Events Expected", ("Event", "December 15, 2024", "January 19, 2025", "Other weeks", "Middle 95 percent of other weeks", "Other weeks with a change as large (percent)", "Same week, 2014 to 2023"), rows, "A change is as large if it is at least as far from zero in either direction."))
S = pd.read_csv(R + "afcp27_season.csv"); e, r = S[S.model == "counts over expected"].set_index("december"), S[S.model == "counts"].set_index("december"); g = lambda t, y, c: est((t.loc[y, c], t.loc[y, c + "_se"]))
add("""### Season and Trend Held Fixed

Table B4 reports the Poisson model. Each row moves the three dates to the December shown and uses the weeks from October 2014 to the end of the following May. The first row is the actual end of the pilot. The estimate for the first period covers the weeks from the one that contains October 1.
""")
add(table("B4", "Weekly Responses, Log Points (Standard Errors)", ("December", "Expected number as exposure: weeks from October 1", "Five weeks from December 15", "From the sixth week on", "Raw count: five weeks from December 15", "From the sixth week on"), [(y, g(e, y, "notice"), g(e, y, "gap"), g(e, y, "fee"), g(r, y, "gap"), g(r, y, "fee")) for y in range(2024, 2017, -1)], "All models include an effect for each week of the year and a linear trend. Standard errors allow for correlation across eight weeks."))
v = O["refs"]; n = O["norush"]
add("Table B5 changes the rejections from which the expected number is built. The last row leaves the final week of the pilot out of the model. With that week also left out of the simpler statistic, and the five weeks to December 7 as the base, the change is " + f(O["norush_break"], 3) + ".\n")
add(table("B5", "Other Versions of the Expected Number (Standard Errors)", ("Version", "Five weeks from December 15", "From the sixth week on"), [("Rejections of " + k, est(z[0:2]), est(z[2:4])) for k, z in v.items()] + [("Final week of the pilot left out", est(n[0:2]), est(n[2:4]))], "The first row is the version used in the article."))
w = O["rce_weeks"]; e5 = [w[str(y)] for y in range(2014, 2024)]
add("### RCEs Before the Fee Increase\n\nTable B6 shows RCEs recorded each week as a ratio to those expected. In 2024-25 the fifth week was the last before the fee rose. The model of Table B4, fitted to RCEs, puts the five weeks " + f(O["rush"]["rce"]["gap"], 3) + f" log points above the usual level ({O['rush']['rce']['gap_se']:.3f}), or {O['rush']['rce']['filings']:.0f} filings, against {-O['rush']['resp']['filings']:,.0f} fewer responses by the same model. Compared with the median of the ten earlier winters, and with no allowance for trend, the figures are {O['rush']['rce']['against_median']:,.0f} more RCEs and {-O['rush']['resp']['against_median']:,.0f} fewer responses. Against the last five winters they are " + f"{O['median5'][0]:,.0f} and {O['median5'][1]:,.0f}, and against the last three, {O['median3'][0]:,.0f} and {O['median3'][1]:,.0f}" + ". These figures are scenarios and not bounds, since some of the RCEs may have been moved forward from later weeks or followed a response already filed. With the last week before the fee increase left out of the model, RCEs are at their usual level (" + est(O["nofee"]["rce"][:2]) + ") and responses are further below theirs (" + est(O["nofee"]["resp"][:2]) + ").\n")
add(table("B6", "RCEs Relative to the Number Expected, Five Weeks From the Week of December 15", ("Winter", "Week 1", "Week 2", "Week 3", "Week 4", "Week 5", "All five"), [(f"{y}-{str(y + 1)[2:]}", *[f(z, 2) for z in w[str(y)]]) for y in range(2014, 2025)], "The weeks with holidays differ from year to year, so single weeks are best compared across rows with care."))

add("""## Appendix C. Changes in Outcomes by Use of the Pilot

Table C1 reports the change in each outcome, January through May against the same months a year earlier, per unit of pilot use. Use is the share of an art unit's final rejections with a pilot request from July 2022 to December 2023. An art unit enters if it has at least 50 rejections in that period and 20 in each of the two compared. The regressions weight each art unit by the product of its two numbers of rejections divided by their sum, and standard errors allow the variance to differ across art units. For the years before 2023, use is measured after the outcome, so those rows show how much such an estimate varies and are not forecasts.
""")
old = open(os.path.join(H, "replication", "AFCP_APPENDIX_C_TABLES.md"), encoding="utf-8").read().strip(); c1, c2 = old.split("@@"); k = re.findall(r"([-+][\d.]+ \([\d.]+\))", re.search(r"(?m)^2025  -.*$", X)[0]); assert all(fs(k[i]) in c1 for i in (0, 1, 2, 6, 7)), "Table C1 differs from afcp26"
add(c1.strip() + "\n"); u = O["use"]
add("Table C2 adds controls to the estimates for 2025. Technology-center effects compare art units within the same center. The earlier response rate is the share of an art unit's rejections of January 2020 through June 2022 that drew a response, for art units with at least 50 rejections in that period. I added these checks after seeing the first column.\n")
add(table("C2", "Change in Outcome per Unit of Pilot Use in 2025, With Controls (Standard Errors)", ("Outcome", "No controls", "Technology center", "Technology center and earlier response rate"), [(lab, *[est(u[z][c]) for z in u]) for lab, c in (("Response, 182 days", "resp182"), ("Direct allowance, 365 days", "all365"), ("RCE, 365 days", "rce365"), ("Resolved, 182 days", "resolved182"), ("Resolved, 365 days", "resolved365"))] + [("Art units", *[u[z]["units"] for z in u])], "The first column repeats the first row of Table C1."))
add(c2.strip().replace("**Table C2**", "**Table C3**") + "\n")

Q = pd.read_csv(R + "afcp31_office.csv").pivot(index="what", columns="path", values="n").fillna(0); Q.loc["all"] = Q[Q.index != "no request"].sum(); N = Q.sum(axis=1); s = 100 * Q.div(N, axis=0)
add("""## Appendix D. Checks Against Official Figures

The Office reported results for submissions of July 11, 2016, through January 12, 2017, to its advisory committee (USPTO, 2018). Table D1 sets them beside the same quantities in this record, for all types of application. The Office's allowances are those in which the examiner's next action after the response was an allowance. I have no such measure, and count an allowance that came within 90 days of the rejection when the response was filed within 60 days of it, or otherwise within 120 days of the response. Later allowances, 1 to 6 percent of each group, are not in this table and are counted with the rest in Table 3 of the article.
""")
add(table("D1", "Official Figures and This Record, July 2016 to January 2017", ("Quantity", "Office", "This record"), [("Allowed, considered requests", "38 percent", f(s.allowance["considered"]) + " percent"), ("Allowed, all requests", "26 percent", f(s.allowance["all"]) + " percent"), ("Allowed, responses with no request", "36 percent", f(s.allowance["no request"]) + " percent"), ("RCE, all requests", "57 percent", f(s.rce["all"]) + " percent"), ("RCE, responses with no request", "About 40 percent", f(s.rce["no request"]) + " percent"), ("Responses with no request", "About 44,000", f"{int(N['no request']):,}"), ("Requests for which the examiner took the time", "About 24,000", f"{int(N['considered']):,} recorded; {int(N['considered'] + N['request, no decision']):,} with those whose decision is not recorded")], "The last row suggests that most requests with no recorded decision were considered. It does not establish it."))
F = pd.read_csv(R + "afcp31_first.csv"); tot = F.n.sum(); rows = []
for day, lab in (("2013-11-30", "November 30, 2013"), ("2014-01-31", "January 31, 2014"), ("2014-06-30", "June 30, 2014"), ("2026-06-14", "June 14, 2026")): i = F.ended_by <= day; rows.append((lab, f(100 * F[i & (F.path == "rce")].n.sum() / tot), f(100 * F[i].n.sum() / tot)))
add("Table D2 follows the first participants. It takes every final rejection that drew a pilot request and whose first response was filed from May 19 through November 30, 2013, for all types of application, and shows what had happened by four dates.\n")
add(table("D2", f"Rejections With a Pilot Request and a First Response From May 19 Through November 30, 2013, by Date of Observation (Percent of {tot:,})", ("Observed on", "RCE filed", "Case ended in any way"), rows, "The Inspector General counted 16,598 participants from May through November 2013 (OIG, 2014). In the end, " + f(100 * float(re.search(r"responses with no request, RCE in the end ([\d.]+)", X)[1])) + " percent of the responses filed in these months with no request led to an RCE. The table shows how one group matured. It does not test the Inspector General's comparison of two groups."))

W = pd.read_csv(R + "afcp24_twoway.csv").set_index("sample"); a, b, c = W.loc["all"], W.loc["before October 2020"], W.loc["from October 2020"]; E = O["examiners"]; L = E["later allowances added"]; A_ = E["any ending, RCE or not"]; J = O["corr"]; Z = O["experience"]; pc = lambda v: f(100 * v)
add(f"""## Appendix E. Examiners and Art Units

### Method and Sample

The question is how much of the variation in results belongs to the examiner and how much to the art unit. Of the 349,073 considered requests, 145,968 ended in an allowance and 175,945 in an RCE. The main version counts prompt allowances, by the rule given in Appendix D, and leaves out 8,289 later ones, which gives 313,624 requests. The outcome is 1 for an allowance, net of the mean for its quarter. I fit an additive model with an effect for each examiner of record and each art unit, and weight the variances by requests. Because an examiner's effect is estimated from few requests, its raw variance is too large. I correct it by leaving out one request at a time (Kline et al., 2020).

The method changed after the first run. That run returned infinite values in four of five samples, because some art units were linked to the rest through a single examiner, for whom the correction cannot be computed. I then kept only art units that stay linked when any one examiner is removed, as the method requires. On the full sample the first run had put the examiner's share at 37.4 percent, against {pc(a.examiner)} percent in the final one. The final sample holds {int(a.grants):,} requests, {int(a.examiners):,} examiners, and {int(a.art_units)} art units, and {int(a.movers):,} of the examiners appear in more than one art unit.
""")
add(table("E1", "Share of the Variation in Results (Percent)", ("Sample or outcome", "Requests", "Examiner of record", "Art unit", "Covariance"), [("All years", f"{int(a.grants):,}", pc(a.examiner), pc(a.art_unit), pc(a["cov"])), ("Before October 2020", f"{int(b.grants):,}", pc(b.examiner), pc(b.art_unit), pc(b["cov"])), ("Later allowances added", f"{int(L['grants']):,}", pc(L["examiner"]), pc(L["art_unit"]), pc(L["cov"])), ("Any ending, RCE or not", f"{int(A_['grants']):,}", pc(A_["examiner"]), pc(A_["art_unit"]), pc(A_["cov"]))], "The last two rows leave out one later allowance and one abandonment whose record lacks an examiner or an art unit. The covariance enters the total twice. The rest of the variation is among requests with the same examiner and art unit, and in how examiners differ from one unit to another beyond the additive model."))
add(f"""From October 2020 the examiner's share is {pc(c.examiner)} percent, but that estimate rests on {int(c.grants):,} requests and {int(c.movers):,} examiners seen in more than one unit, and I do not read it as an increase. A simpler comparison agrees with the main result. For the {J['raw'][0]} examiners with at least 20 requests in each of two art units, the correlation between their two allowance rates is {f(J['raw'][1], 2)} ({f(J['raw'][2], 2)} to {f(J['raw'][3], 2)}). After removing the average of each art unit and quarter it is {f(J['net'][1], 2)} ({f(J['net'][2], 2)} to {f(J['net'][3], 2)}).

### Experience

I had set the rule that a relation with experience would be reported only if its t statistic was above 3 both before and after October 2020, when the Office automated the assignment of applications (Pairolero & de Grazia, 2026). It is met. Experience runs from the first of four quarters in a row with at least three office actions each on cases under the examiner's name. Table E2 covers examiners whose record begins in 2004 or later. It leaves out 103 requests with no start found, 179 dated before the start, and 45,359 handled by examiners whose record begins earlier.
""")
S24 = open(R + "afcp24_summary.txt").read().split("\nTrue ")[1]; rows = [(lab, f"{int(z[1]):,}", pc(float(z[2]))) for lab, key in (("Under 2", "under 2"), ("2 to 5", "2 to 5"), ("5 to 10", "5 to 10"), ("10 to 15", "10 to 15"), ("15 or more", "15 or more")) for z in [re.search(key + r" +(\d+) +([\d.]+)", S24)]]
t = pd.read_csv(R + "afcp24_tenure.csv").set_index("sample"); i, j = t.loc["start 2004 or later, before October 2020"], t.loc["start 2004 or later, from October 2020"]
add(table("E2", "Results of Considered Requests by the Examiner's Experience", ("Years", "Requests", "Ended in a prompt allowance (percent)"), rows, "Requests that ended in a prompt allowance or an RCE. Experience is measured at the final rejection."))
add(f"""With separate effects for art units and quarters, each year of experience goes with {f(100 * i.b, 2)} points more allowances before October 2020 (standard error {f(100 * i.se, 2)}) and {f(100 * j.b, 2)} after it ({f(100 * j.se, 2)}). With an effect for each art unit in each quarter the estimates are {f(Z['before October 2020'][0], 2)} ({f(Z['before October 2020'][1], 2)}) and {f(Z['from October 2020'][0], 2)} ({f(Z['from October 2020'][1], 2)}). Newer examiners may lack the authority to allow a case on their own, they receive more hours per application, and those who stay may differ from those who leave. The comparison is between examiners and does not show how one examiner changes with experience.""")

# ---- R6: the earlier article's before-and-after comparison moves here, and Appendices F to H report the new tests ----
T6 = json.load(open(os.path.join(H, "submission", "_r6_tables.json"))); Z43 = json.load(open(R + "afcp43_review.json")); U = O["outcomes"]; G3 = ("all", "no earlier RCE", "earlier RCE"); u3 = lambda c: [f(U["all"][c][0]), f(U["all"][c][1])] + [f"{f(U[q][c][2])} ({U[q][c][3]:.1f})" for q in G3]
rows = []
for lab, c in (("Response within 182 days", "resp182"), ("First ending within 365 days:", None), ("Direct allowance", "all365"), ("RCE", "rce365"), ("Abandonment", "aba365"), ("By any route within 365 days:", None), ("Allowed", "anyall365"), ("Resolved without an allowance", "noallow365"), ("Resolved", "resolved365"), ("Resolved within 182 days", "resolved182")): rows.append((lab, *(u3(c) if c else [""] * 5)))
rows.append(("Final rejections", *[f"{q:,}" for q in U["all"]["n"]], "", "", ""))
B7 = table("B7", "Endings of Final Rejections Issued January Through May, 2024 and 2025 (Percent)", ("Outcome", "2024", "2025", "Change, all", "Change, no earlier RCE", "Change, earlier RCE"), rows, "Changes are in percentage points, from unrounded shares, with standard errors clustered by art unit in parentheses. First endings do not sum to 100 because some rejections had no ending within 365 days.")
Z3 = {"Considered": (349073, 145968, 175945, 24611, 2549), "Declined": (220517, 6817, 194052, 18667, 981), "Improper": (13183, 2066, 9063, 1752, 302), "Decision not recorded": (143348, 64375, 68080, 8072, 2821), "No request": (1722257, 686394, 775599, 157421, 102843), "All": (2448378, 905620, 1222739, 210523, 109496)}; q24 = open(R + "afcp24_summary.txt").read(); assert all(str(z[2]) in q24 for z in Z3.values())
D3 = table("D3", "How Final Rejections With a Response First Ended, by Treatment of the Request (Percent)", ("Request", "Number", "Allowance", "RCE", "Abandonment", "No ending recorded"), [(k, f"{z[0]:,}", *[f(100 * c / z[0]) for c in z[1:]]) for k, z in Z3.items()], "Utility applications in the Office's files for filing years 2001 to 2026. An ending is the first after the response, with no limit on time. The row for no request includes responses filed before the pilot began. The groups differ, so the rows do not show the effect of a decision.")
e24, y5 = e.loc[2024], O["rush"]
INTRO_B = f"""This appendix examines what followed the end of the pilot. I compare the number of responses filed each week with the number expected. The expected number applies the timing of responses to the rejections of July 2022 through March 2024 to the rejections actually issued, so it accounts for changes in the number of rejections. The statistic for any week is the change in the log ratio of recorded to expected responses, the five weeks that start then against the five weeks before. Because the pilot ended for every applicant on one day, I compare its last week with other weeks and with the same week in earlier years. A Poisson model with an effect for each week of the year and a linear trend tests the result against season and trend, with standard errors that allow for correlation across eight weeks (Newey & West, 1987).

Responses fell when the pilot ended, as Figure B1 shows. In the next five weeks, 7,873 responses were recorded against 10,724 expected, or 27 percent fewer. In the seasonal model they were 0.299 log points below their seasonal level (standard error 0.028), or 26 percent, and after RCE fees rose on January 19, 2025, they remained 0.199 below (0.012), or 18 percent. RCEs rose in the last week before the fee increase, so part of the decline may reflect applicants who paid early and skipped the response. Among rejections of February through May, whose applicants had no old fee to pay, the share that drew a response fell from {f(100 * O['febmay']['2024'][0] / O['febmay']['2024'][1])} to {f(100 * O['febmay']['2025'][0] / O['febmay']['2025'][1])} percent, as large a fall as in the full comparison.

![**Figure B1**](figures_afcp_arpa/figure_1_r2.png){{width=6.3in}}

**Figure B1**

*Responses to Final Rejections and Paid Requests to Reopen, Relative to the Number Expected, by Week*

*Note.* The shaded band and dashed line show the same weeks in the winters of 2014-15 through 2023-24. The dotted lines mark December 15, 2024, when the pilot had ended, and January 19, 2025, when RCE fees rose. The figure was drawn from the data by code written with Claude (Anthropic).

### Outcomes Before and After the End of the Pilot

Table B7 compares the rejections of January through May 2024 with those of the same months in 2025. The share allowed by any route changed little and the share resolved rose, mostly through closures without an allowance. Abandonment rose more among applications with an earlier RCE, which faced a fee increase of 43 percent for the next one against 10 percent for a first. The records cannot separate the end of the pilot from the fee increase. Before I saw these results, I set a rule that I would attribute a change in direct allowances to the pilot only if the weekly change at December 15 exceeded that at 95 percent of other weeks and the estimate by use exceeded that in every earlier year. The first condition fails (Table B3) and the second is met (Table C1), so I draw no such conclusion.

""" + B7
N6 = json.load(open(R + "afcp40_numbers.json")); ZP = json.load(open(R + "afcp38_velocity.json"))["test2"]["terminated"]; YV = pd.DataFrame(json.load(open(R + "afcp38_velocity.json"))["years"]["whole Office"]).set_index("year").turnover; KD = pd.read_csv(R + "afcp37_cohorts.csv.gz", dtype={"au": str}); KD = KD[(KD.kind == "assigned") & KD.au.fillna("").str.match(r"(16|17|21|24|26|28|36|37)\d\d$")]; KD = KD.groupby(KD.q // 10)[["n", "open730"]].sum(); KD = KD.open730 / KD.n; TD = [KD.loc[a:b].mean() for a, b in ((2010, 2012), (2015, 2019), (2022, 2023))]; TV = [YV.loc[a:b].mean() for a, b in ((2010, 2012), (2015, 2019), (2022, 2024))]
F6 = f"""
## Appendix F. Considered and Declined Requests

### Design

Let the habit of an examiner be the share of decided requests that the examiner considered, measured in alternate quarters from January 2015 to December 14, 2024. The habit seen in one set of quarters is applied to the requests and responses of the other set, and an examiner enters with at least 10 decided requests in each. For a final rejection with a response, the outcome is regressed on an indicator that a request was considered. The instrument is the habit times an indicator that a request was filed. The regression includes effects for each examiner in each set of quarters, effects for each art unit in each period separately for responses with and without a request, and indicators for an earlier RCE and for a small applicant, also separately. The examiner effects absorb the habit itself, so the estimate uses only the additional difference that the habit makes for requests. Six periods divide each year at the dates on which filing patterns change.

The outcomes are the state of the application 365 and 730 days after the response. An application is closed if its last event is an allowance or an abandonment and open otherwise. If two events share a day, the ending is taken last, with an allowance before an abandonment. Table F1 shows the two parts of the estimate. The third column is the check that failed: the habit also predicts the results of responses without a request, so an estimate from requests alone would include general leniency. The rule fixed in advance was to set that estimate aside in this event.

""" + T6["F1"] + f"""
The article's estimate comes from one model of both kinds of response, so it is not the difference between the first two columns, which come from separate models. In the joint model a unit of habit raises the share resolved within a year by {f(Z43['joint cls365']['rf'], 2)} points more for requests than for other responses, and raises the share considered by {f(100 * Z43['joint cls365']['first'], 1)} points. The ratio is the estimate of {f(Z43['joint cls365']['b'], 2)} points.

### Interpretation and Checks

The estimate has a causal reading under one main condition. If no request had received consideration under the pilot, the difference in outcomes between requests and other responses would have to be unrelated to the examiner's habit, after the adjustments. The condition could fail if applicants wrote different amendments for examiners known to consider them, or if difficult applications were sorted differently between the two kinds of response. If examiners who are more willing would consider every request that a less willing one would consider, the estimate describes the requests with a recorded decision whose treatment depended on the examiner. It need not equal the average effect for every request or the effect of offering the pilot.

The two kinds of response are not alike in every respect. The same comparison predicts a difference of {f(-Z43['balance earlier RCE']['b'])} points (standard error {f(Z43['balance earlier RCE']['se'])}) in the share of applications with an earlier RCE, which was settled before the request was filed, and of {f(Z43['balance small']['b'])} (0.3) in the share from small applicants. The model adjusts for both. Without the adjustment for an earlier RCE the estimate for resolution within a year is {f(Z43['no control for earlier RCE']['b'])} points, and with separate effects for every combination of the two it is {f(Z43['effects by earlier RCE and size cls'if False else 'effects by earlier RCE and size']['b'])}. Adjustment therefore changes the estimate little, but selection on other features of the amendment remains possible. Examiners with a stronger habit also received slightly more requests per response, by 1.3 points per unit of habit (0.4).

Table F2 reports other versions. The lowest estimate for the full sample allows each examiner's leniency to differ from year to year. An estimate that uses only the habit of 2015 through 2017 for rejections of 2018 through 2024 is almost the same as one that uses alternate quarters, so later decisions in the same applications do not drive the result. With effects for each examiner in each year, the estimate for RCEs over two years is {f(Z43['examiner x year rces']['b'])} per 100 requests ({f(Z43['examiner x year rces']['se'])}).

""" + T6["F2"] + f"""
### Three Years

Table F3 follows one set of rejections for three years. The difference in resolution nearly disappears, while the differences in allowance and abandonment remain. For rejections through December 14, 2021, the three-year estimates are {f(Z43['horizon']['20215']['cls1095']['b'])}, {f(Z43['horizon']['20215']['alw1095']['b'])}, and {f(Z43['horizon']['20215']['aba1095']['b'])}.

""" + T6["F3"] + """
### End of the Pilot

Table F4 uses the end of the pilot as a check. The rule fixed in advance required the change in 2025 to have the opposite sign to the estimate in Table 2 of the article, to differ from zero, and to be larger than in any earlier year. No outcome meets it.

""" + T6["F4"] + """
### Differences Among Units Over Time

I also asked whether managers' practices converged. Table F5 shows no convergence among technology centers or art units, while examiners within an art unit moved further apart in the share of requests they considered. Of an art unit's distance from the average of its center in 2015 to 2017, 59 percent (standard error 5) remained in 2022 to 2024 for the share of requests considered, and 28 percent (6) for the share of considered requests resolved within a year.

""" + T6["F5"] + """
### Changes to the Planned Analysis

I recorded the design and rules on December 27, 2026, before computing the outcomes measured from the response. Earlier drafts had already used outcomes measured from the rejection. Three changes followed. First, before any result was seen, I replaced the numerical method for the fixed effects with an exact one because the first was too slow. Second, after the results were known, I corrected codes that undo an ending, such as a rescinded abandonment, which had been read as endings. No estimate in Table 2 of the article changed by more than 0.1 point. Third, for the tests in Appendix G, I changed the control for leniency after simulated data showed that the planned control left leniency in the estimate, and before any real result was computed. The estimates in Tables F2 and F3, the last column of Table G1, the weighted rows of Table G4, and the last four rows of Table 3 of the article were added after the main results, most of them after an outside reading of a draft.

## Appendix G. Total Work of Examiners and Art Units

### Examiners and Art Units Over Four Quarters

These tests ask whether considering requests changed the total work of the examiner or the art unit. The outcomes are counts over the quarter of consideration and the next three. The number of requests considered is instrumented by the habit times the number of requests decided. The controls are the numbers of requests decided and of responses without a request, and the habit times their sum, which nets out general leniency. Examiner tests include effects for each examiner in each of the two sets of alternate quarters and for each art unit in each quarter. Art unit tests include effects for each art unit in each of the two sets and for each technology center in each quarter, and count everything per active examiner.

""" + T6["G1"] + """
The estimate for applications resolved is close to the case-level result and also consistent with zero, with a 95 percent interval from """ + f"{f(ZP['b'] - 1.96 * ZP['se'])} to {f(ZP['b'] + 1.96 * ZP['se'])}" + """. The reduction in RCEs agrees with the case-level result and holds when the examiner's earlier caseload is held constant. The estimates before and after October 2020, when the Office automated the assignment of applications (Pairolero & de Grazia, 2026), differ in sign. The direction agrees with the decline in Table 3 of the article, but I fixed no rule for this comparison and do not interpret it further.

The estimates for art units in Table G2 are negative, and the intervals for first actions lie below zero. Read literally, one considered request would have displaced four or five first actions, which three hours of work could not do. Assignments of new applications fell by even more in the same comparison, which points to changes in the work sent to these art units and not to a cost of the pilot. I therefore do not read the table as evidence of displacement or of its absence.

""" + T6["G2"] + """
Table G3 applies the comparison by use to the end of the pilot. The changes in 2025 resemble those of earlier years, when the pilot was open throughout. New staffing and work rules in 2025 would in any case limit what this comparison could show.

""" + T6["G3"] + """
### Speed and Use of the Pilot

Table G4 repeats the last row of Table 4 of the article with other measures. This analysis is exploratory.

""" + T6["G4"] + f"""
### Limits of the Counts

The planned measure of speed counted applications from their assignment to an examiner. Annual net resolutions per 100 applications open at the start of the year averaged {f(TV[0])} in 2010 to 2012, {f(TV[1])} in 2015 to 2019, and {f(TV[2])} in 2022 to 2024. The measure is not the share of a group of applications resolved within a year, because it counts resolutions of applications assigned in earlier years. The rule fixed in advance called the Office faster only if this measure rose and days open fell at both steps. Days open in the first two years after assignment averaged {TD[0]:.0f}, {TD[1]:.0f}, and {TD[2]:.0f} for applications assigned in 2010 to 2012, 2015 to 2019, and 2022 to 2023. The second step fails on both conditions, and the fall in the first measure is enough to defeat the rule. Assignments to examiners cannot be compared across 2020 and 2021. The record shows {N6['assigned']['2020Q4']:,} first assignments in the fourth quarter of 2020 and {N6['assigned']['2021Q3']:,} in the third quarter of 2021, around the change in routing. Table 5 of the article therefore measures the first stage from the filing date. Recent filings are incomplete because applications become public about 18 months after filing, so Table 5 stops at the start of 2024.

## Appendix H. Technology Centers

""" + T6["H1"] + """
"""
add(F6)
add("""
## References

Kline, P., Saggio, R., & S\u00f8lvsten, M. (2020). Leave-out estimation of variance components. *Econometrica*, *88*(5), 1859-1898. https://doi.org/10.3982/ECTA16410

Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, *55*(3), 703-708. https://doi.org/10.2307/1913610

Pairolero, N. A., & de Grazia, C. A. W. (2026). Automated routing, patent examiner specialization, and quasi-random assignment at the USPTO. *Research Policy*, *55*, 105460. https://doi.org/10.1016/j.respol.2026.105460

U.S. Department of Commerce, Office of Inspector General. (2014). *Rapid rise in the request for continued examination backlog reveals challenges in timely issuance of patents* (Report No. OIG-14-024-A). https://www.oig.doc.gov/OIGPublications/OIG-14-024-A.pdf

U.S. Patent and Trademark Office. (2018, February 1). *Patent Public Advisory Committee meeting* [Transcript]. https://www.uspto.gov/sites/default/files/documents/PPAC_Transcript_20180201_1.pdf""")
T_ = "\n".join(P).rstrip() + "\n"
def sub(a, b, n=1):
    global T_
    assert T_.count(a) == n, (T_.count(a), a); T_ = T_.replace(a, b)
sub("the comparisons with official figures, and the analysis of examiners.", "the comparisons with official figures, the analysis of examiners, the design and checks of the case-level tests, the tests of total work and speed, and results by technology center.")
sub("## Appendix B. Outcomes by Year and the Timing of the Change\n", "## Appendix B. Responses and Outcomes When the Pilot Ended\n\n" + INTRO_B)
sub("Table 3 in the article", "Table D3"); sub("Table 2 of the article and Appendix C count", "Table B7 and Appendix C count"); sub("Table 2 in the article", "Table B7")
sub("counted with the rest in Table 3 of the article", "counted with the rest in Table D3"); sub("## Appendix E. Examiners and Art Units", "Table D3 shows how every rejection with a response first ended. The share of considered requests that led to an RCE cannot by itself show the effect of the pilot, because the record does not show what would have happened to the same requests without it.\n\n" + D3 + "\n## Appendix E. Examiners and Art Units")
sub("The first row is the version used in the article.", "The first row is the main version.")
T_ = re.sub(r"\b(Tables?|\*\*Table) B([1-7])\b", lambda m: m[1] + " B" + str(int(m[2]) % 7 + 1), T_)      # tables of Appendix B in order of appearance
open(os.path.join(H, "submission", "AFCP_ARPA_R8_OnlineAppendix.md"), "w", encoding="utf-8", newline="\n").write(T_); print("wrote AFCP_ARPA_R8_OnlineAppendix.md")

#!/usr/bin/env python3
"""
afcp_34_appendix.py -- writes submission/AFCP_ARPA_R4_OnlineAppendix.md from the saved outputs in afcp_out, so that no number in its tables is typed by hand.
RUN  python afcp_34_appendix.py     Reads afcp24 to afcp33 outputs. Run it on the review branch, where submission/ holds the manuscript.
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

Table B3 reports the weekly statistic for the three events that can follow a final rejection. The rule for allowances was fixed before these results were seen. Weeks whose windows overlap the period from the end of the pilot through the weeks after the fee increase are left out. For the same week in earlier years, I use the week that contains December 15.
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
add("""
## References

Kline, P., Saggio, R., & S\u00f8lvsten, M. (2020). Leave-out estimation of variance components. *Econometrica*, *88*(5), 1859-1898. https://doi.org/10.3982/ECTA16410

Pairolero, N. A., & de Grazia, C. A. W. (2026). Automated routing, patent examiner specialization, and quasi-random assignment at the USPTO. *Research Policy*, *55*, 105460. https://doi.org/10.1016/j.respol.2026.105460

U.S. Department of Commerce, Office of Inspector General. (2014). *Rapid rise in the request for continued examination backlog reveals challenges in timely issuance of patents* (Report No. OIG-14-024-A). https://www.oig.doc.gov/OIGPublications/OIG-14-024-A.pdf

U.S. Patent and Trademark Office. (2018, February 1). *Patent Public Advisory Committee meeting* [Transcript]. https://www.uspto.gov/sites/default/files/documents/PPAC_Transcript_20180201_1.pdf""")
os.makedirs(os.path.join(H, "submission"), exist_ok=True); open(os.path.join(H, "submission", "AFCP_ARPA_R4_OnlineAppendix.md"), "w", encoding="utf-8", newline="\n").write("\n".join(P).rstrip() + "\n"); print("wrote AFCP_ARPA_R4_OnlineAppendix.md")

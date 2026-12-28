"""Compare the AFCP ledger with figures the Office gave to its Patent Public Advisory Committee on February 1, 2018
(responses filed July 11, 2016 to January 12, 2017), and count requests with no recorded decision by year.
Run: python afcp_25_office_check.py --data <metering_out>.  Reads afcp_episodes.csv; writes afcp_out/afcp25_office_check.txt."""
import argparse, os, sys
import numpy as np, pandas as pd

p = argparse.ArgumentParser(); p.add_argument("--data", required=True); a = p.parse_args()
E = pd.read_csv(os.path.join(a.data, "afcp_episodes.csv"), usecols=["foa_date", "episode_type", "disposition", "path", "days_foa_foar"], low_memory=False)
E["r"] = pd.to_datetime(E.foa_date, errors="coerce") + pd.to_timedelta(E.days_foa_foar, unit="D"); d = E.disposition.fillna("none")
E["what"] = np.where(d != "none", d, np.where(E.episode_type == "afcp", "request, no decision", np.where(E.r.notna(), "response, no request", "no response")))
g = (len(E), int((E.what == "considered").sum()), int(((E.what == "considered") & (E.path == "rce")).sum()))
if g != (2483372, 350504, 176173): sys.exit("GATE FAIL %s. Nothing written." % (g,))
w = E[(E.r >= "2016-07-11") & (E.r <= "2017-01-12")]; t = pd.crosstab(w.what, w.path); req = [k for k in t.index if k != "response, no request"]; t.loc["all requests"] = t.loc[req].sum()
n = t.sum(axis=1); s = pd.concat([n.rename("rounds"), (t.div(n, axis=0) * 100).round(1)], axis=1); q = E[E.what.isin(req)]; y = pd.crosstab(q.r.dt.year.astype("Int64"), q.what, margins=True)
out = "GATE PASS %s\n\nResponses July 11, 2016 to January 12, 2017, percent by ending\n%s\n\nRequests by year of the response\n%s\n\nFINISHED\n" % (g, s.to_string(), y.to_string())
print(out); open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "afcp_out", "afcp25_office_check.txt"), "w").write(out)

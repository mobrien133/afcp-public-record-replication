# Replication files: A Popular Pilot at Two Levels

Code and output files for the article "A Popular Pilot at Two Levels: Case Outcomes and Unit Performance at the U.S. Patent Office" (After Final Consideration Pilot 2.0, AFCP 2.0).

All outputs are counts and estimates. No application number or examiner name is included. The application records are public but too large to include (about 10 GB). Section 3 says where they come from.

## 1. What can be rerun from these files

Run from this folder, with a recent Python (tested on 3.13) and `pip install -r requirements.txt`.

| Step | Command | Rebuilds | Time |
| --- | --- | --- | --- |
| 1 | `python afcp_26_tests.py` | Weekly comparisons, art-unit exposure estimates, groups, launch (Online Tables B4, C1, C3). Its last column of earlier years uses the Sunday on or after December 15; Online Table B4 takes that column from step 5 | under a minute |
| 2 | `python afcp_27_season.py` | Yearly outcomes and the seasonal model (Online Tables B2, B5) | seconds |
| 3 | `python afcp_28_figure.py` | Online Figure B1 | seconds |
| 4 | `python afcp_31_review_cells.py` | Online Tables D1 to D3, the main examiner results | under a minute |
| 5 | `python afcp_33_revision.py` | Online Tables B1, B3, B6, B7 and C2, the size of the RCE rush, other definitions of the examiner results | under a minute |
| 6 | `python afcp_36_effect_tests.py --recode` | Tables 2 and 3, Online Tables F1, F4 and F5 | minutes |
| 7 | `python afcp_38_velocity_tests.py` | Online Tables G1 to G3 (planned columns), planned measure of speed | minutes |
| 8 | `python afcp_39_velocity_by_unit.py`, then `python afcp_40_r6_numbers.py` | Tables 4 and 5, Online Tables G4 and H1, size of the pilot | about 5 minutes |
| 9 | `python afcp_43_review_checks.py` | Online Tables F2 and F3, last column of G1, weighted rows of G4 | about 10 minutes |
| 10 | `python afcp_41_r6_tables.py` | All tables of steps 6 to 9 as text, and Figure 1 | a minute |
| 11 | `python afcp_34_appendix.py` | Writes the online appendix from the saved outputs | seconds |
| 12 | `python afcp_29_check_manuscript.py` | Compares about 390 items in the manuscript and appendix (numbers, tables, style, citations) with the outputs | seconds |

Steps 1 and 4 stop with an error if a result differs from the saved one, and step 5 stops if its known counts are not reproduced. Steps 2 and 5 to 9 rewrite their files; expect differences only in the last digits. Steps 10 and 11 write to a `submission` folder and make it if needed. Step 12 needs the manuscript, which is not part of the public files.

Step 1 leaves out the Inspector General rows, which need the application records. Step 4 rebuilds those that the article reports.

## 2. Which output holds which result

| Result | File in `afcp_out` | Script |
| --- | --- | --- |
| Tables 2 and 3; Online Tables F1, F4, F5 | `afcp36r_effects.json` and `.txt`, from `afcp35r_cells.csv.gz` | `afcp_36` |
| Online Tables G1 to G3 | `afcp38_velocity.json` and `.txt`, from `afcp37_flows.csv.gz` and `afcp37_cohorts.csv.gz` | `afcp_38` |
| Tables 4 and 5; Online Tables G4, H1 | `afcp39_art_units.csv`, `afcp40_numbers.json` | `afcp_39`, `afcp_40`, `afcp_41` |
| Online Tables F2, F3; exploratory parts of G1, G4 | `afcp43_review.json` and `.txt` | `afcp_43` |
| Online Tables B1, B3, B6, B7, C2, E1 | `afcp33_revision.json` and `.txt`, `afcp33_examiner_cells.csv.gz` | `afcp_33` |
| Online Table D3 | `afcp24_summary.txt`, `afcp31_ledger.csv` | `afcp_24`, `afcp_31` |
| Online Figure B1 | `afcp23_daily.csv.gz`, `afcp23_age.csv.gz` | `afcp_28` |
| Online Table A1, the ordinary response code alone | `afcp32_timing.csv`, `afcp32_month.csv`, `afcp32_daily.csv.gz`, `afcp32_age.csv.gz` | `afcp_32` |
| Online Tables B2, B5 | `afcp27_year.csv`, `afcp27_season.csv`, `afcp27_week.csv` | `afcp_27` |
| Online Tables B4, C1, C3 | `afcp26_tests.txt` | `afcp_26` |
| Online Tables D1, D2 | `afcp31_office.csv`, `afcp31_first.csv` | `afcp_25`, `afcp_26`, `afcp_31` |
| Online Tables E1, E2 | `afcp24_twoway.csv`, `afcp24_tenure.csv`, `afcp31_examiner_cells.csv.gz` | `afcp_24`, `afcp_31` |

Main count files: `afcp23_month.csv.gz` (month of the final rejection by art unit, earlier RCE and applicant size), `afcp23_daily.csv.gz` (events by the date they happened) and `afcp23_age.csv.gz` (events by days since the rejection). In them `resp` is a response, `req` a pilot request, `rce` a request for continued examination, `all` a direct allowance, `aba` an abandonment, `anyall` an allowance by any route, `resolved` an allowance or abandonment by any route, and the number is the follow-up in days. `later` is 1 if the application had an earlier RCE.

In the examiner cells the examiner is a random number whose key was not kept, and each file uses different numbers. The source records name examiners, so a person with those records could match some of them again.

## 3. The full pipeline

| Order | Script | What it does |
| --- | --- | --- |
| 1 | `metering_01_build_oa_panel.py` | Dated events for every application, from the bulk files |
| 2 | `afcp_episodes.py` | One row for each final rejection that drew an after-final response |
| 3 | `afcp_21_panel_checks.py`, `afcp_23_outcomes.py` | Counts for every final rejection; `afcp_23` keeps utility applications |
| 4 | `afcp_24_examiners.py`, `afcp_25_office_check.py`, `afcp_26_tests.py --data` | Results that need application records |
| 5 | `afcp_31_review_cells.py --data`, `afcp_33_revision.py --data` | The aggregated counts for steps 4 and 5 of Section 1 |
| 6 | `afcp_32_coding.py` | How responses and pilot requests are coded, from all 27 event files |
| 7 | `afcp_35_effect_cells.py --recode --data` | Outcomes of every final rejection one, two and three years later |
| 8 | `afcp_37_flow_cells.py --bulk` | Applications assigned, begun and resolved by quarter, from the bulk files |

The ledger in `afcp31_ledger.csv` has five responses dated 1995 to 2000. They come from older applications that the bulk files place in 2001 or later, and they do not affect the results.

Source: Patent File Wrapper bulk files, retrieved June 2026, USPTO Open Data Portal, https://data.uspto.gov. Paths in the usage notes are those of the author's computer.

`afcp21_examiner.csv.gz` is not included, because its examiner codes were made from names. `afcp_24` and the build step of `afcp_31` need it; `afcp_21` makes it. `tp_out/t8/tp08_month.csv` and `tp_out/t7/tp02_daily.csv` are counts from a related study, used only to check `afcp_20` and `afcp_21`.

## 4. What was fixed in advance, and what was not

The headers of `afcp_21`, `afcp_23`, `afcp_24` and `afcp_26` record designs fixed before each full run. They were not registered anywhere. Only two rules bear on the claims: the rule for allowances (`afcp_26`), which was not met, and the rule for examiner experience (`afcp_24`), which was. The fall in after-final responses was found while checking the sample. The seasonal model (`afcp_27`) and everything in `afcp_32` and `afcp_33` were added after that result was known. The method of `afcp_24` was changed after its first run; its header and Appendix E say why.

For the tests added on December 27 and 28, 2026, the headers of `afcp_35` and `afcp_36` and the file `AFCP_38_VELOCITY_DESIGN.md` hold the design and rules, written before the outcomes they concern were computed. Earlier drafts had used other outcomes from the same records. Changes made later are listed there and in Appendix F. `afcp_39`, `afcp_40` and `afcp_43` are exploratory: they were written after the main results were known, and `afcp_43` after an outside reading of a draft. The planned measure of speed (`afcp_38`) did not meet its rule.

## 5. Run but not reported in the article

- `afcp_20_episode_checks.py`: first checks on the event file. Most of them covered all application types. `afcp_23` to `afcp_26` replace it.
- `afcp_22_dated_sensitivity.R`: sensitivity analysis of an earlier design, which followed art units month by month around the end of the pilot. The estimates moved with the choice of reference month, one of them from positive to negative, and small departures from parallel trends removed them. That design was dropped. Its inputs are not included.
- `afcp_episodes.py` also writes a field for hours that can add an interview to three hours, which the pilot did not allow. No script here uses it.
- An earlier version of the paper and its scripts. No number in the article comes from them.

## 6. License and citation

The code is under the MIT License (see `LICENSE`). To cite these files, use the Zenodo record of the release you used. Author: Michael O'Brien, University of North Carolina at Greensboro, https://orcid.org/0009-0002-8028-843X.

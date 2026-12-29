# AFCP velocity test: design and rules, fixed 2026-12-27 before any flow was computed

Question (Michael O'Brien): compare applications assigned to an art unit with applications terminated, controlling for the number of examiners over time. Are applications moving through faster?

Already known when this was written: the results of afcp_36 (a considered request closes 7.6 more of 100 applications within a year, 2.0 within two) and Office-wide figures on inventory published by the Office. No flow by art unit had been computed.

## Measures, art unit by quarter (afcp_37)
- Assigned: first docketed to an examiner. Terminated: allowed or abandoned, less reopened. An RCE is not a termination.
- **Net flow = assigned minus terminated**, per active examiner. This is the growth of the pile, exactly.
- **Terminated per active examiner.** Active = at least one Office action in the art unit in the quarter; check with at least five.
- **Turnover = terminated divided by applications open at the start of the quarter.** This is velocity in the strict sense.
- Time: share terminated 2, 3 and 4 years after assignment and days open, by quarter of assignment; the same from the first action. The wait for a first action and the time after it are always shown apart.
- First actions per active examiner, because time spent on requests may come out of new cases.

Net flow alone does not show speed: it also falls when fewer applications are assigned. Net flow and turnover are read together.

## Tests
1. **Did the Office move faster?** Yearly table, 2010 to 2025, whole Office and by technology center; description only. "Faster" needs higher turnover and fewer days open in 2015-19 than 2010-12, and again in 2022-24 than 2015-19. A net flow that improves only because fewer cases were assigned is reported as such.
2. **Examiner test (main).** Examiner by quarter, 2015Q1 to 2024Q3. Outcomes: terminated, first actions, rejections and RCEs in the quarter and the next three. Regressor: requests considered, instrumented by the examiner's habit (share of decided requests considered, other half of alternating quarters, 10 or more decided in each) times requests decided. Controls: requests decided, plain responses, habit times plain responses. Examiner effects and art unit by quarter effects; errors by examiner.
3. **Art unit test.** Same, by art unit, all counts per active examiner; art unit effects and technology center by quarter effects; errors by art unit. Outcomes: net flow, terminated, turnover, first actions.
4. **End of the pilot.** Art units by requests considered per examiner in 2022Q3 to 2023Q4; change in each measure from 2024Q1-Q3 to 2025Q1-Q3, technology center effects, the same change in 2017 to 2024 as placebos. Staffing and work rules changed in 2025, so this test is support only.

## Rules
- **The pilot sped up the art unit:** test 2 shows more terminations (95 percent interval above zero) and test 3 agrees in sign with turnover, and first actions do not fall by an offsetting amount.
- **Gain on one case, cost to another:** terminations rise and first actions fall, both intervals away from zero.
- **Not shown:** anything else. The interval is then set beside the size implied by afcp_36 (about 0.08 more terminations within a year per request considered). If the interval holds both zero and that size, the test cannot tell.
- Habit times plain responses is reported. If it moves terminations as much as habit times requests does, the result is general leniency and not the pilot.
- Placebo years are shown whatever they say.

## Limits known now
The examiner and art unit are the latest on the file, so earlier work may be credited to a later examiner. Examiner counts come from recorded actions and not payroll. Hours are not recorded. Applications abandoned before publication may be missing. The Office changed its routing of new applications in October 2020, so results are also shown before and after.

## Change to a check, 2026-12-27, before any flow was seen
The first full run stopped because one final rejection of 3,916,527 differed. It carries the code OPA, which is not an art unit. The check still needs an exact match in every numbered art unit, and now allows up to 5 differences in codes that are not four digits. The tests use numbered art units only.

## Change to tests 2 and 3, 2026-12-28, before any effect was computed
On simulated outcomes the control "habit times plain responses" left general leniency in the estimate (found 21 where the truth was 0). It is replaced by habit times all responses, plain and with a request, so the estimate is what the habit does for requests beyond what it does for plain responses. This is the comparison used in test B of afcp_36, with the same assumption that leniency works alike on both. The two parts are still reported apart.

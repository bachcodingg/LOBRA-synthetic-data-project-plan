# Mahedi: slides outline and Saturday hand-over (tasks M4, M5)

## Slides (4 to 5, presented on 8 Dec)

Each slide has one message (its title) and one exhibit. Numbers come from `make report` and
`make figures` on the real data only.

| # | Title (the message) | Exhibit | Source |
|---|---|---|---|
| 1 | Warehouses can't share their data, because it reveals workers, stock and demand | One record with the secret fields marked (demo page step 1) | `site/index.html` |
| 2 | We test three questions with rules fixed before the results | RQ1 to RQ3 next to the 10 decision rules and the 3 outcomes | Ch 3, section 3.5 |
| 3 | One pipeline scores 4 generators x 5 seeds on fidelity, utility and privacy | Pipeline diagram: prepare, generate, fidelity / utility / privacy, statistics, verdict | Ch 4, section 4.1 |
| 4 | [[Privacy finding, e.g. "GaussianCopula makes no copies and stays as far from real rows as unseen data"]] | Bar per generator: exact copies, DCR 5th percentile vs holdout, Anonymeter risk with CI | `privacy.csv`, demo page step 7 |
| 5 | [[Verdict, e.g. "LOBRA verdict: share under agreement"]] | Pass/fail mark per rule for both candidates, then the outcome (demo page step 8) | `make report` |

Ali presents utility (2 to 3 slides) between slides 3 and 4. The results table from Ch 5 is the
core slide and is shown once. The demo page is shown live for 2 minutes after the slides.

## Saturday 18:00 hand-over to Hanh, Anish and Sadaf (Ch 6 and 7)

1. After Ali's real-data run (task A1), run `make prelim`. It prints a Markdown summary of
   aggregates only (scores, rates, counts), marked PRELIMINARY, and lists what is still missing.
2. Check that the first line does **not** say "FAKE 50-ROW DATA". If it does, the results came
   from the fixture run, not the real data.
3. Paste it under the message below and send it in the team chat by 18:00. If the 5-seed run isn't
   finished, send what exists: the summary states how many seeds it includes.

> Hi Hanh, Anish and Sadaf, here are the preliminary numbers for Ch 6 and 7. They are from
> [[n]] of 5 seeds and may still change; the final numbers come on Sunday evening. The privacy
> attacks (Anonymeter) are [[included / still running]]. Please don't quote these as final.
>
> [[paste the output of `make prelim` here]]

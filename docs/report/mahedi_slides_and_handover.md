# Mahedi: slides and Saturday hand-over (tasks M4, M5)

## Slides

The deck is generated: `make writeup` writes `results/report/LOBRA_slides.pptx` (10 slides, the
presenter's name on each: Mahedi has the problem, questions, pipeline, privacy and verdict slides;
Ali fidelity, utility and the results table; Gia the recommendation). Slide titles state the
finding with its number, taken from the results.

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

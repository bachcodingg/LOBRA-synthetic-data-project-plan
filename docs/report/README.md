# Report pack

| Chapter | Source | How it is made |
|---|---|---|
| Ch 3 Data audit, preparation, research design | [`ch3_data_and_design.md`](ch3_data_and_design.md) | Written by hand; facts from the 2 Dec audit |
| Ch 4 Pipeline | [`ch4_pipeline.md`](ch4_pipeline.md) | Written by hand; describes the code |
| Ch 5 Results | [`src/templates/ch5_results.md.j2`](../../src/templates/ch5_results.md.j2) | Generated from the result CSVs by `make writeup` |
| Ch 8 Conclusion and recommendation | [`src/templates/ch8_conclusion.md.j2`](../../src/templates/ch8_conclusion.md.j2) | Generated from the result CSVs by `make writeup` |
| Slides (10) | `src/writeup.py` (`build_slides`) | Generated; titles state the finding with its number |

`make all` on the real data ends with `make writeup`, which writes to `results/report/`:

* `ch5_results.md`, `ch8_conclusion.md`: the two chapters with every number filled in.
* `LOBRA_report_chapters.docx`: Ch 3, 4, 5 and 8 with tables and figures, ready to paste into the
  team's shared Word file next to the other chapters.
* `LOBRA_slides.pptx`: 10 slides (presenter on each), 16:9.

Every number comes from `results/*.csv`, so the chapters, slides and demo page always agree. On the
fake fixture (`LOBRA_FIXTURE=1`) every page and slide is stamped "FAKE DATA". Read the generated
text once before submitting: the sentences are correct for any result, but you may want to add
your own interpretation.

The Saturday hand-over to the Ch 6/7 writers is in [`mahedi_slides_and_handover.md`](mahedi_slides_and_handover.md).

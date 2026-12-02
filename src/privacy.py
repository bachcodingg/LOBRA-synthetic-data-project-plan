"""Privacy (RQ3): exact copies, DCR and Anonymeter attacks.

- Exact copies of real_train rows (rule: config.thresholds.max_exact_copies).
- DCR synthetic->train vs holdout->train, 5th percentile (scaled numeric + one-hot,
  Euclidean). Sanity check only, not a guarantee (Ganev & De Cristofaro 2023).
- Anonymeter singling out, linkability (config.privacy.linkability_aux_columns),
  inference per config.privacy.protected_columns, control = real_holdout.
Output: results/privacy.csv.

Owner: Mahedi (copies, DCR; task M1), Ali (Anonymeter; task A3). Schedule: Fri 4 Dec
(copies, DCR); Sat 5 Dec (Anonymeter). See docs/work_assignment.md.
"""

from __future__ import annotations


def main() -> None:
    raise NotImplementedError(
        "privacy.py: copies + DCR Fri 4 Dec (Mahedi, M1); Anonymeter Sat 5 Dec (Ali, A3)."
    )


if __name__ == "__main__":
    main()

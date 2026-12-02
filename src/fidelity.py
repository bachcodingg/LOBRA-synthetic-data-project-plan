"""Fidelity (RQ1): SDMetrics quality + business rules for every synthetic table.

- SDMetrics evaluate_quality (column shapes, column pair trends, overall) and run_diagnostic.
- Business rules, % of rows breaking each: (1) stockout rule, (2) stock <= capacity
  (reference rate config.domain.real_capacity_violation_rate), (3) temperature and
  humidity inside real ranges, (4) Section_ID / Product_ID only take values seen in real data.
  Reuse src.audit.stockout_rule_holds, capacity_violation_rate, range_violation_rates.
Output: results/fidelity.csv, one row per (generator, seed).

Owner: Mahedi. Schedule: Thu 3 Dec pm.
"""

from __future__ import annotations


def main() -> None:
    raise NotImplementedError("src/fidelity.py is scheduled for Thu 3 Dec pm (owner: Mahedi).")


if __name__ == "__main__":
    main()

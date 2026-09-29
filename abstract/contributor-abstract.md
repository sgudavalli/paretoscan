# Contributor abstract

**Title:** *ParetoScan: A Cross-System Benchmark of Cost–Accuracy Tradeoffs for Semantic Filters in Commercial OLAP*

**Subtitle (optional, for email):** *How much accuracy does each dollar buy—at nominal scale, across six engines.*

**Research stance:** The need for semantic filters in analytics is real: analysts increasingly want to filter and aggregate with natural-language predicates. Commercial OLAP platforms expose several ways to run them—row-wise LLM functions, compact in-warehouse classifiers, learned proxies, and cascades—but vendors rarely document the Pareto frontier. Cheaper paths almost always trade accuracy or recall for cost and latency. We do not claim a configuration that is simultaneously cloud-cheap, row-complete, and fully accurate. This benchmark maps what is possible: at a fixed budget on a realistically sized, labeled table, how many rows are classified correctly, how many are skipped or mislabeled, and what the itemized cloud bill is—via a systematic cross-engine benchmark that fixes query intent, dataset, and ground-truth labels while varying execution strategy and database system (**BigQuery**, **Redshift**, **Fabric**, **Databricks**, **Snowflake**, **ClickHouse**), with fair baselines and reproducible artifacts.

---

## Abstract

Analysts increasingly want to filter and aggregate data with natural-language predicates. Commercial OLAP platforms expose several ways to run such *semantic queries*: row-wise LLM functions, compact in-warehouse classifiers, learned proxies that approximate expensive scorers, and cascades that escalate only uncertain rows. Yet vendors rarely document the **Pareto frontier**: at a fixed budget on a realistically sized table, how many rows are classified correctly, how many are skipped or mislabeled, and what the **itemized cloud bill** is.

We present **ParetoScan**, a controlled benchmark that fixes query intent, dataset, and ground-truth labels while varying execution strategy and database system. We unify vendor operators (e.g., **AI.IF**, **AI_CLASSIFY**) under one semantic-filter interface. Our taxonomy covers: (i) row-wise LLM integration via native functions and UDFs; (ii) compact in-warehouse decision models (e.g., **Julia-1**, a 144M-parameter CPU model); (iii) learned proxies with tunable selectivity; (iv) cascades. On **Amazon Polarity** (**400K labeled rows**), we compare **BigQuery**, **Redshift**, **Fabric**, **Databricks**, **Snowflake**, and **ClickHouse**, reporting latency distributions, documented dollar cost, precision/recall/F1, and operational reality (cold start, timeouts, in-warehouse vs. metered API). As an anchor, a local Julia-1 UDF pilot on 200 Polarity reviews reaches **71.5% accuracy**; the full cross-engine cost–accuracy frontier follows.

**Our contribution** is an experimental study yielding actionable, quantified tradeoffs — when a cheap proxy suffices, when a small in-UDF model is the sweet spot, and when managed LLM services are worth the cost — with open, reproducible scripts and artifact layouts.

---

## Questions this project answers

**RQ1 — Vendor exposure.** What semantic-filter operators does each vendor expose, and under what constraints? We catalog the API surface per engine (UDF, managed AI SQL, external endpoints) and the practical limits — row limits, model choices, concurrency caps — verified hands-on, not from slide decks.

**RQ2 — Execution reality.** Do proxy, cascade, and in-UDF strategies actually execute at nominal scale on each engine? We run the same SQL workload on every engine and report failures, silent degradation, and partial coverage honestly.

**RQ3 — Cost–accuracy frontier.** How much accuracy for how much cost? We plot cost vs. F1/recall curves at fixed selectivity and the cost to reach a target F1, reporting the *current* frontier with concrete numbers (e.g., our Julia-1 pilot at **71.5% accuracy**; Chung et al.'s lightweight proxy reaching near-LLM accuracy — **0.782 vs. 0.853 macro-F1** on FEVER — at a fraction of the cost) rather than a projection.

**RQ4 — Itemized cloud cost.** What is the nominal-scale cloud cost? We break down the dollar bill per engine and strategy on the benchmark dataset — compute, inference, and egress where applicable.

**RQ5 — Operational stress.** How do semantic predicates behave under operational stress? We measure cold start, concurrent queries, timeouts, and partial failures, and distinguish what runs in-warehouse from what calls a metered API.

**RQ6 — Fairness of comparison.** Is the comparison fair across systems? We fix labels and queries, and ensure latency includes data movement, not model time alone.

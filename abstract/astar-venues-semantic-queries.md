# A* Venues for Cost-Efficient, Low-Latency Semantic Queries in Databases

**Goal:** Survey existing techniques for writing cost-efficient, low-latency semantic queries in database systems, run experiments, and deliver a paper.

Venues below are ranked by CORE (A*). Always check each venue's current call for papers for dates and track details.

---

## Primary targets (databases)

https://2027.msrconf.org/

### VLDB (via PVLDB)
- Best fit and the most practical option: rolling monthly deadlines.
- The **Experiments, Analysis & Benchmark** category matches a goal of surveying techniques, running experiments, and delivering a paper.
- Submissions go through Microsoft CMT. Guidelines: https://www.vldb.org/pvldb/volumes/20/submission
- Volume 20 (VLDB 2027): deadline on the 1st of each month, 5:00 PM Pacific, with the abstract due by the 25th of the previous month. Final deadline is March 1, 2027.
- CMT opens for each cycle on the 20th of the previous month.
- Single-blind: names and affiliations go on the first page.
- Next realistic cycle (as of Sept 27, 2026): **November 1, 2026** (abstract by October 25).

### SIGMOD
- The other top database venue.
- Semantic operators and LLM-query optimization have been a hot area recently, so competition is strong.
- The bar favors novel techniques over pure surveys.

### ICDE
- Also A*, and a bit more accessible.
- Has an experiments and analysis track.

---

## Secondary targets (if the ML/NLP angle is stronger)

| Venue | When it fits |
|---|---|
| NeurIPS / ICML / ICLR | You propose a new learning method (e.g., a proxy or routing model) and evaluate it as ML work |
| ACL / EMNLP | The contribution is mostly about language-model behavior rather than database systems |
| KDD, WWW, SIGIR | You frame the work around retrieval, search, or web-scale data |

---

## Non-A* but worth knowing

- **CIDR**: respected database venue for early or vision-style ideas. Check its CORE ranking if that matters to you.
- **Workshops at SIGMOD/VLDB** on LLMs and data management: good for early feedback and lower-stakes visibility.

---

## Positioning advice

Decide early which kind of paper this is, because it changes how you design the experiments.

| If your contribution is... | Aim for | Experiment design |
|---|---|---|
| A systematic study: taxonomy of techniques, controlled cost/latency experiments, clear findings | VLDB Experiments & Analysis track, or ICDE | Breadth and fair baselines |
| A new technique that beats the baselines | SIGMOD or VLDB research track | A clear novel idea with strong ablations |

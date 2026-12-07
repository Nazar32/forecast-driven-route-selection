# Minute-level KUA for the resubmission (Reviewer 2, comment 3)

Written on 07.12.2026, before any minute result was read.

Edited for publication: an internal module name (section "Minute truth and minute exposure") was replaced by the name of the function in `src/p3_r1_minute.py`, and a first name (section "Changed headline") by "the authors". Nothing else was changed.

## Question
The paper uses an hourly approximation. If an alert overlaps any part of an hour, the hour counts as under alert. Route
kilometres go to the hour of their mid time. The question is whether an exact minute-level exposure gives the same
rankings and the same headline results.

## Runs
- 2025 oblast confirmation: `p3v6/raion_exp/obl_c2025`. C4 is the strategy `blend50` at margin 0.
- 2026 district confirmation: `p3v6/raion_exp/anchor_final`. C4 is the strategy `blend50` at margin 0.
- The forecasts come from the stored `probs.npz` of each run.
- The script scores the 4 corridors and the 78 OD pairs of OSM primary, with the stored candidates in `_cand.json`.
- Every strategy keeps the route that it chose under the paper's protocol. Only the scoring changes.
- Gate: the script reproduces the stored hourly pooled reduction of every strategy in `eval.json` to 0.01 points,
  and the printed CIs. If the gate fails, the script stops and the failure is reported.

## Minute truth and minute exposure
- The alert intervals of a unit are the merged intervals of the evaluation code (`unit_intervals`, levels oblast and
  raion). The truth is the same as in the run: oblast_any for 2025, raion for 2026.
- If [m, m+1) overlaps an interval, minute m is under alert. The start goes down to the minute and the end goes up,
  as in `minute_truth` of `src/p3_r1_minute.py`.
- Consistency test: "any minute of hour u under alert" must give the hourly presence on the evaluation window.
- Graph routes get their minute profile from the edge pieces. Each piece is spread evenly over its own drive time.
- Corridor routes get their minute profile from the ORS geometry sub-segments, by mid time. The profile is
  normalised to the route length D, as the hourly bins are.
- KUA_min(r, t) is the sum, over the minutes after departure, of the km of r driven in that minute in a unit under
  alert.

## Reported numbers
All of these numbers are reported, whatever they show.
1. A request is one OD pair or corridor at one decision hour. For each request the script compares the hourly and
   the minute KUA of the K candidates with Kendall tau-b and Spearman rho.
2. A rank correlation needs two non-constant vectors. The report gives the share of requests where both vectors are
   constant, and the share where exactly one is constant.
3. For the other requests the report gives the mean, the median and the 10th percentile of tau-b and of rho.
4. Same best route: the share of requests where the argmin sets of hourly and minute KUA intersect (ties at
   1e-9 km). This is the choice of the oracle. The choices of the other strategies are fixed and do not change.
5. Headlines with the minute metric: the pooled OSM reduction of C4 against the fixed static route, with the same
   CI as the paper. The CI is a moving-block bootstrap with 72 h blocks, 2000 resamples and seed 42.
6. C4 minus rolling Markov, with the same paired 3-day block CI as the paper.
7. The same numbers for rolling Markov, rolling static, reactive and oracle. Corridors are point estimates.
8. The ratio of mean minute KUA to mean hourly KUA of the static route. It shows how much the hourly approximation
   counts in excess.

## Changed headline
A headline counts as changed in either period in two cases:
- the minute CI of C4 against static, or of C4 minus rolling Markov, contains 0.
- the minute point estimate differs from the hourly one by more than the half-width of the hourly CI.
A changed headline goes to the authors before it is written into the paper.

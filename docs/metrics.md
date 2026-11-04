# Evaluation

The task is **instance detection**: finding how many neurons there are and
where each one is. The metric has to reward that, and pixel-overlap measures
do not.

## Why not Dice or mean IoU

Both are pixel-level. A model that fuses a cluster of adjacent somata into one
blob covers almost all the right pixels and scores well, while having detected
the wrong number of cells. On densely packed fields — exactly where the
interesting comparisons happen — that failure is invisible to a pixel metric.

Dice, mean IoU and a global method-versus-method IoU were all removed for this
reason.

## Headline metric

The headline metric reproduces the Neurofinder benchmark exactly, so numbers
are comparable to published scores. Read off the `neurofinder` 1.1.1 and
`regional` 1.1.2 sources, the algorithm is:

- A region's centre is the **unweighted mean of its pixel coordinates**.
- Matching is **greedy in ground-truth order**: for each ground-truth region
  in file order, take the nearest *remaining* predicted centre and accept it
  if the distance is **strictly** below the threshold. Matched predictions are
  removed, so matching is one-to-one.
- The threshold is **5 px**.
- `recall = matches / n_ground_truth`, `precision = matches / n_predicted`,
  `F1 = 2·(recall·precision)/(recall+precision)`.
- `inclusion` is the mean fraction of a matched ground-truth region's pixels
  covered by its prediction; `exclusion` is the mean fraction of the
  prediction's pixels falling inside the ground-truth region. Both are
  averaged over matched pairs only.

Greedy-in-order is not an approximation of something better — it is what the
benchmark does, and reproducing published numbers means reproducing it.
Optimal assignment via `scipy.optimize.linear_sum_assignment` is available in
`match_centroids(method="optimal")` but is never used for headline numbers,
because it would not be comparable. On dense fields the two genuinely differ:
`tests/test_evaluate.py` contains a case where greedy scores one match and
optimal scores two.

## Why the metric is reimplemented

`neurofinder` 1.1.1 cannot run under numpy 2: it imports `numpy.NaN`, which
was removed in 2.0. Rather than pin numpy backwards for one function, the
algorithm is reimplemented in `src/evaluate.py`.

That reimplementation is **verified against the real package**. The genuine
package was run with its single incompatible import patched, on 14 cases built
from real `02.00` ground truth — exact matches, uniform shifts, jitter,
subsets, grown and shrunk regions, spurious extra detections, reversed
ordering, and densely packed clusters where the greedy rule matters. Every
case agreed to within **4.4e-16**. Three further cases (empty prediction,
empty ground truth, both empty) raise `IndexError` in the original and return
zeros here, which is the only deliberate behavioural difference.

Those reference values are pinned in `tests/test_evaluate.py` and must not be
adjusted to match a code change: a disagreement means the code is wrong.

## Secondary metric

IoU-matched F1 at thresholds 0.5 and 0.3, one-to-one and greedy by highest
IoU, is reported alongside. It exists so the write-up can show a conclusion
does not depend on the matching convention. Unlike the centroid rule it is
order-independent.

Centroid matching is the more forgiving of the two: a prediction offset by a
couple of pixels still matches by centre while failing an IoU threshold. Both
are reported rather than choosing whichever flatters a result.

## Region representation

Ground truth is kept as a list of coordinate arrays, not as a label image.
A label image cannot represent two neurons that share a pixel — one simply
overwrites the other, silently losing a neuron — and it discards file order,
which the greedy matching rule depends on. Label images are derived on demand
for visualisation and for pixel-level metrics.

## Per-neuron bookkeeping

Scoring also returns, for each ground-truth neuron, which prediction matched
it. That list is what supports the two analyses that need more than a summary
number: which neurons each method finds, and whether detection depends on how
active a neuron is. It is stored in `experiments/metrics/<uid>.json` and kept
out of the CSV, where a list is not a sensible cell value.

## When the headline metric fails

Centroid matching accepts a prediction whose centre is within 5 px of a
labelled neuron's centre. That tolerance is fixed, while neuron density is
not, so on a dense enough recording the tolerance approaches the spacing
between neighbouring cells and a prediction can match a neighbour of the cell
it actually covers.

`03.00` is past that point. It holds 621 neurons at 1.7007 px/um with a median
labelled area of 131 px, so a cell is about 12.9 px across and neighbours sit
roughly 10 px apart -- about twice the matching tolerance. The same
predictions score:

| metric | 03.00 |
| --- | --- |
| centroid F1 | 0.923 |
| IoU-50 F1 | 0.164 |

Those cannot both describe the same segmentation. The centroid metric has
saturated; the overlap metric is the honest one.

`03.00` is therefore still run, scored and logged, and excluded from pooled
hypothesis results with that reason recorded in `src/splits.py`. The exclusion
is the default in `scripts/analyse_hypotheses.py`, so the reported numbers do
not depend on remembering a flag; `--include-all` puts it back for
inspection. This is a limit of the benchmark's matching rule, not of the
recording, and it is the reason IoU is reported alongside throughout.

`04.01` is a separate case and is **not** excluded. Its metric is sound; only
its frame rate differs (3 Hz against 7-8 Hz). The analysis pools it and prints
a note saying so.

## Activity bias, and why the slopes are paired

H3 asks whether a detector's recall depends on how active a neuron is. For
each labelled neuron the per-neuron table records an activity score -- event
count and peak dF/F, reported separately because they disagree for a neuron
with one large transient -- and whether each method detected it. Detection is
then regressed on activity by logistic regression, and the fitted slope is the
bias statistic. Activity is standardised, so a slope reads as the change in
log-odds of detection per standard deviation of activity and is comparable
across recordings with different activity ranges.

**The slope is fitted within each recording and the two methods compared as a
pair.** Pooling every neuron from every recording into one fit gives a
different and wrong answer, because recordings differ in both average activity
and average detection rate, and that between-recording variation bends the
pooled slope:

| | Cellpose slope |
| --- | --- |
| pooled over 6353 neurons | 0.712 |
| mean of 18 per-recording slopes | 0.308 |

The pooled figure is more than twice the per-recording one. Fitting within a
recording removes the recording's own mean activity and mean detection rate
from the comparison, and pairing the two methods removes anything else
particular to that recording. The reported statistic is the paired difference
across recordings, with a bootstrap interval over recordings and a sign test.

Two confounds were checked rather than assumed away:

- **Visibility.** A detector that misses small, dim cells looks
  activity-biased, because small dim cells also fire less. Adding cell area
  and trace noise as covariates leaves both slopes essentially unchanged
  (Cellpose 0.712 to 0.655, correlation 0.892 to 0.808), so the dependence is
  on activity itself. `mean_dff` is deliberately not used as a covariate: it
  is an activity measure, and adjusting for it would remove the effect.
- **Ceiling.** A method that already detects almost everything has no room
  for activity to matter. Cellpose's slope does fall as its own F1 rises
  (r = -0.480), but the correlation detector's slope tracks it almost
  identically (r = -0.478), so the paired difference is unaffected.

A logistic fit has no finite slope when every neuron is detected, or none is.
That is reported as not identifiable rather than as a slope of zero, and such
draws are dropped from the bootstrap instead of being counted as no bias --
"too strong to quantify from this sample" is not the same as "no effect".

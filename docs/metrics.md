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

# Pipeline

```
raw stack (T, H, W)
      │
      ├── motion correction ──────────────┐   (once, in place, shared)
      │                                   │
      ├── background subtraction          │
      ├── dF/F                            │
      │                                   │
      ▼                                   ▼
 correlation map                    mean / std / max projections
      │                                   │
      ▼                                   ▼
 temporal detection                 morphological detection (Cellpose)
      │                                   │
      └──────────── fusion ───────────────┘
                      │
                      ▼
             centroid-matched scoring
```

## Preprocessing

Motion correction, then dF/F, then background subtraction. Frozen across every
condition, so comparisons differ only in the detector.

**Motion correction runs once, up front, in place**, and both evidence paths
use the result. It previously ran inside the preprocessing function, which
returned only the dF/F stack, leaving the projections to be taken from the
uncorrected data — so the morphology detector was scored on motion-blurred
images while the temporal detector was not. Correcting in place also avoids a
second full-size stack, about 8 GB on a full recording.

**Background subtraction runs after dF/F, not before.** Subtracting a blurred
copy centres the data near zero and makes it partly negative; dF/F would then
divide by a negative baseline. Measured on `02.00`, doing it first gave a
baseline of −155 and pinned 64% of the output to the lower bound. Applied to
the dF/F stack instead, the same operation removes the shared slow component
with the arithmetic intact.

**dF/F** takes the 10th percentile per pixel over the whole recording, after
averaging each pixel over `--dff-window-seconds`. The smoothing is what makes
a low percentile usable at all: 24.6% of raw values are exactly 0, so the
unsmoothed 10th percentile is 0 for 97% of pixels. The baseline is floored,
with the floor anchored to the brightest baseline so a collapse stays bounded
rather than producing ratios around 1e18. The result is **not clipped**; the
previous clip at [−1, 20] destroyed exactly the peak amplitudes the activity
analysis depends on.

Per-neuron activity is **not** read off this stack. A single pixel in a single
frame is shot-noise dominated here. Traces are extracted as raw ROI means and
converted by `trace_dff`, where spatial averaging makes the baseline well
defined.

## Memory

A full recording is 8000 × 512 × 512 float32, about 8.4 GB. Every stage that
would otherwise allocate a second full-size array is either in place or
tiled over space:

| Stage | Naive cost | Approach |
| --- | --- | --- |
| motion correction | +8.4 GB | in place |
| dF/F baseline | +8.4 GB | tiled percentile |
| correlation map | +8.4 GB | tiled accumulation |
| projections | +8.4 GB | tiled mean/std/max |

Tiling is exact, not approximate: the temporal filter mixes no pixels, so
splitting space with a halo gives bitwise the same map. This is tested
against the untiled implementation at several tile sizes.

Peak usage is roughly the stack plus the dF/F result, about 17 GB.

## Detection

**Temporal.** Each pixel's average Pearson correlation with its neighbours in
a 5×5 window, after a temporal low-pass filter. Neuron bodies appear as bright
blobs because their pixels fluctuate together. Thresholded, then connected
components filtered by area.

**Morphological.** Cellpose on a projection of the motion-corrected raw stack.
The mean projection is the default rather than the maximum: a maximum
projection brightens active cells, which would make the morphology channel
partly activity-dependent and confound the activity-bias analysis.

Cellpose 4.x ignores `model_type` and always loads its single `cpsam` model,
so the argument is gone and the model actually used is what gets logged.

## Fusion

Three independent mechanisms, so the question is not answered by one
implementation:

| Route | How | Retraining |
| --- | --- | --- |
| decision | union of both detectors' regions, duplicates dropped | none |
| input | mean, std and correlation as three Cellpose channels | none |
| score | Cellpose's probability map combined with the correlation map, then thresholded | none |

Three channels is the hard limit, not a choice: cpsam's patch embedding is
`(1024, 3, 8, 8)`, so exactly three input channels fit. A fourth would need
that layer replaced and retrained. The maximum projection is the one dropped —
largely redundant with mean and std, and activity-biased.

Duplicate detections are matched on IoU **or** centre distance. Either test
alone misses cases: two detections of one neuron can have near-coincident
centres with little pixel overlap when one is much larger, and can overlap
substantially with centres further apart.

Score-level fusion thresholds the combined map with Otsu rather than the
temporal detector's fixed threshold, since the combined map sits on an
arbitrary normalised scale.

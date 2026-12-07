# Recordings outside Neurofinder

Every other result here is measured on Neurofinder: mouse cortex, one
benchmark, one annotation convention. H1 found that fusion helps on
held-out labs, but those were still four Neurofinder series scored by the
same rule as the rest. This page is the check on whether any of it
survives data the benchmark had no part in.

```bash
python scripts/run_external.py --movie <recording> --rate-hz <rate> \
    [--rois <folder of ImageJ .roi>] --fusion
```

With labels the run is scored by `src.evaluate`, the same matcher and the
same 5 px radius as every Neurofinder number, so the figures compare
directly. Without labels there is no F1, and the run reports region counts,
sizes, trace SNR and how far the two detectors agree with each other.

## The recordings

| Recording | What it is | Frames | Labels |
| --- | --- | --- | --- |
| Zebrafish `Fish1_Right` | 7 dpf larva, nuclear H2B-GCaMP6f, multiphoton | 200 @ 1 Hz | 396 ImageJ ROIs, Cellpose-derived; see below |
| `6s.tif` | One neuron with its dendritic arbor | 360 | none |
| `Cropped_Cb_NLS_gray.tif` | Dense nucleus field, two clusters | 58 | none |

Only the first is a labelled population of cell bodies, which is the task
this project addresses, so it carries the result. The other two are
reported because of what they expose.

## The labelled result

Zebrafish against Neurofinder, both scored identically:

| Detector | Zebrafish F1 | Neurofinder mean |
| --- | --- | --- |
| cellpose | **0.765** | 0.502 |
| correlation | 0.169 | 0.346 |
| fusion_channels | 0.618 | 0.528 |

Cellpose scores higher on a different organism, indicator, microscope and
lab than on the benchmark it was measured against.

**That is weaker evidence than it looks.** The deposit accompanies a
published Fiji analysis workflow in which cell ROIs are produced by Cellpose
and then curated, so its labels are a silver standard derived from a
morphological segmentation rather than an independent annotation. The
Cellpose here is not that one: a different major version, a different model,
a different projection, no curation. But a score for any Cellpose against
Cellpose-derived labels is not independent evidence that morphological
evidence transfers, and the correlation map is correspondingly being scored
against a target built the morphological way. The numbers are reported
because the run was identical to every other one here. They are not used to
support the transfer claim.

The correlation map falls by half, but its precision is **0.881** against a
recall of 0.093: it finds few cells and is right about nearly all of them.
That is the same division of labour H1 reports, at an extreme: temporal
evidence locates a small, confident subset.

### Two Neurofinder models, tested out of sample

Both were fitted on the 18 Neurofinder recordings and asked to predict this
one before it was scored.

**The fusion model holds.** H1 found fusion's gain over the better single
detector falls as the fraction of silent neurons rises (r = -0.617,
p = 0.0064). The zebrafish is 50% silent, beyond Neurofinder's range of
0.01 to 0.32. Extrapolating predicts a gain of **-0.149**; the observed
fusion minus cellpose is **-0.147**. Fusion hurts here, by the amount the
model says it should.

That is one point and the agreement to 0.002 is partly luck. The claim is
that the result is consistent with the model, not that a single recording
validates it.

**The temporal model fails, and the reason is informative.** Events per
neuron per 1000 frames is the strongest Neurofinder predictor of temporal
F1 (r = +0.734), and the zebrafish sits *inside* its fitted range at 4.92:

| Predictor | r on Neurofinder | Fitted range | Zebrafish | Predicts |
| --- | --- | --- | --- | --- |
| events/neuron/1000 frames | +0.734 | 0.92 – 7.96 | 4.92, inside | +0.460 |
| events/neuron | +0.682 | 2.87 – 49.18 | 0.98, outside | +0.247 |
| fraction silent | -0.697 | 0.01 – 0.32 | 0.50, outside | -0.101 |
| frames | +0.458 | 1825 – 8000 | 200, outside | +0.196 |

Observed: **+0.169**.

The best Neurofinder predictor is the worst here, and the weakest one is
the closest. Dividing by recording length removes exactly what limits the
correlation map on this recording. Neurofinder could not reveal that,
because every one of its series runs 1825 to 8000 frames, a four-fold
range within which length has little room to matter. At 200 frames the
zebrafish is nine times shorter than anything in the benchmark.

So the H1 activity finding stands within the range it was fitted on, and
its normalisation does not transfer outside that range. Restricted range is
a limitation of a Neurofinder-only analysis, and it is only visible from
outside.

## What the unlabelled recordings expose

**`6s.tif` is not this task.** It shows a single neuron and its dendritic
arbor, with two or three somata. Cellpose finds 5 regions, which is about
right; the correlation map finds 12, several of them in empty background.
A method for detecting populations of cell bodies has nothing to say about
a recording of one cell's morphology. The overlay shows this more directly
than the counts do.

**`Cropped_Cb_NLS_gray.tif` breaks the temporal path visibly.** At 58
frames the correlation map detects 89 regions, nearly all of them *outside
the tissue*, in the black background. Cellpose finds 38 on real nuclei in a
field holding several hundred, so it under-detects badly. Fusion finds 200
and covers the tissue far better than either.

The label-free agreement measure caught this without ground truth:
F1 = 0.016 between the two detectors, 1.1% and 2.6% in the two directions.
When two detectors reading independent evidence agree on almost nothing,
one of them is wrong, and here the overlay shows which.

That recording also broke the dF/F baseline. It is an 8-bit export whose
background is exactly zero, and the baseline is a per-pixel low percentile,
so 99.5% of pixels floored and the traces exploded, giving a reported SNR
around 1e32. Region counts and positions are unaffected: Cellpose reads the raw
projection, and neighbour correlation is unchanged by a per-pixel scale
factor. No trace measure from that run is usable, and the script now says
so rather than printing the number.

## Two traps worth knowing about

**Labels belong to one copy of a recording.** The zebrafish dataset ships
two registered copies of the same field. The ROIs match one of them; they
sit 8.9 px off the other. Neighbouring cells here are 16.7 px apart, so
9 px of offset takes a perfect score to F1 = 0.005. Scoring against the
wrong copy returns near-zero without failing, which reads exactly like a
detector that does not generalise. The first run of this analysis made
that mistake.

`run_external.py` now checks before any detector runs: it shifts the labels
around and reports whether they sit on brighter pixels somewhere else.
Matched labels report an offset of (0, 0).

**A frame rate is required and is not in the file.** Neurofinder carries it
in `info.json`; a bare TIFF does not. dF/F baseline smoothing is defined in
seconds, so the rate sets the window every trace is normalised by. The
script refuses to guess. The zebrafish rate (1 Hz) is documented in the
dataset's README; the rate used for the two lab recordings is an assumption
and is recorded as such.

## Reading these numbers

One labelled external recording is one recording, and its labels are not
independent of one of the two detectors being compared. It is consistent
with the fusion model extrapolating; it cannot establish that morphological
evidence transfers. The temporal comparison is confounded by length and rate
together, which is why it is reported as a failure of the normalisation
rather than a measurement of the detector.

What the recording does establish is the restricted-range problem: every
Neurofinder series runs 1825 to 8000 frames, and no analysis inside that
range could have shown that the chosen normalisation breaks outside it. That
finding does not depend on the labels at all.

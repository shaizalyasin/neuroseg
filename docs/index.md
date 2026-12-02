# Documentation

| Document | Covers |
| --- | --- |
| [data.md](data.md) | The 19 Neurofinder series, lab-level splits, what the raw data is actually like |
| [pipeline.md](pipeline.md) | Preprocessing, both detectors, the three fusion routes, memory |
| [metrics.md](metrics.md) | Scoring, why pixel-overlap metrics are rejected, verification against the benchmark |
| [experiments.md](experiments.md) | The experiment log, reproducing a run, and the seed question |
| [cluster.md](cluster.md) | Running on NHR@FAU TinyGPU, start to finish |
| [external.md](external.md) | Recordings from outside Neurofinder, and what transfers |

## Quick orientation

Calcium imaging gives two independent kinds of evidence that a neuron sits at
a location: how it looks in a summary image, and how its pixels fluctuate over
time. Correlation detection uses only the fluctuation and is blind to silent
cells. Cellpose uses only the appearance and is blind to activity. This
repository runs both, scores them against Neurofinder ground truth, and
combines them three different ways.

Start with [pipeline.md](pipeline.md) for what the code does, and
[metrics.md](metrics.md) for how results are judged.

# Files of models, pipelines and online learners

Three formats share the rules of [chosen models](auto-model.md): binary and little-endian, 8 bytes of magic at the start, the CRC-32 (IEEE) of everything before it at the end, sizes as unsigned 64-bit numbers, flags and enumerations as one byte, values as IEEE 754 binary64. A reader checks everything before it hands out a model: a damaged file is refused or gives a model that is valid in itself. Reading allocates nothing; the `_open` functions report the memory that a model needs.

| Magic | Functions | Content |
| --- | --- | --- |
| `GFRAWM1\n` | `gf_raw_model_write`, `gf_raw_model_read` | a model of [`model.h`](../include/gofast/model.h): task and kind, the pipeline, an optional order of the features, labels, predictor, calibration, threshold, target scaling and the names of the record fields |
| `GFPIPE1\n` | `gf_pipeline_write`, `gf_pipeline_read` | a pipeline alone: every column with its encoder and fill, and the scaling |
| `GFONLN1\n` | `gf_online_learner_write`, `gf_online_learner_read` | an [online learner](../include/gofast/online_learner.h): settings, network, stored samples, prequential results, drift detector, counters and random stream |

The predictor of a raw model is a network, with or without batch normalization, a linear or logistic regression, boosted trees, a Hoeffding tree or an adaptive random forest. Online trees are written in depth-first order with the histograms of every leaf, the samples a young tree still collects, background trees, drift detectors and random streams. A tree, forest or online learner read back therefore goes on learning exactly like the saved one; the tests compare both to the last bit.

Not part of a file: the state of the optimizer of a network (see `gf_optimizer_json_write`), callbacks, and the unused places of trees. Writing a model with a weight that is not finite fails.

A new version of a format gets a new magic; files are not converted.

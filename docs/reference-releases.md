# Comparison with gopher-learn

What gofast-ml has of [gopher-learn](https://github.com/breskos/gopher-learn) v0.21.1, commit `82bc5d6c23f6228476cad06c4cf6319c8af3fa96`, package by package. "Equal" means compared with stored results of the reference; "own" means that the feature exists with decisions of its own, so results differ. The two libraries exchange no files.

| Area of gopher-learn | In gofast-ml | Missing |
| --- | --- | --- |
| `nn` | equal: layers, training, optimizers, schedules, custom losses, gradients, batch and layer normalization, text summary | several threads inside one training |
| `gbdt` | equal: all losses, missing values, categories, monotone constraints, sampling, TreeSHAP; several threads | |
| `linear`, `cluster`, `pca` | equal | |
| `evaluation` | equal, with the printed tables in `text.h` | |
| `hoeffding`, `drift`, `anomaly` | equal, with saved state | |
| `online` | equal: `online_learner.h` | |
| `service` | equal over recorded runs; the library leaves locks and files to the caller, `gofast serve` has both | |
| `learn`, `encoders` | formats equal; encoders and loaders tested without reference data | |
| `tune` | equal: `tune.h`, and `grid.h` for trees, networks and linear models | sample weights in the searches |
| `engine` | equal: `gf_restart_fit` | |
| `auto` | own: folds and holdouts, so the results differ; the same scores and limits | |
| `model` | own: `records.h`, and `schema.h` with `pipeline.h` and `model.h` as parts | see below |
| `explain` | equal: permutation importance | |
| `onnx` | own export and import, checked in ONNX Runtime, with names of columns and classes and sets of categories | |
| `persist` | own files for every model | |
| `report` | HTML reports of the command | |
| command line | all commands | |

## Models on raw records

`gf_records_fit` takes the settings of `model.Train`: sizes, losses, missing values and categories inside the trees, monotone columns, class weights, ensembles, and lags, windows and differences of any column. What is left:

- other scaling than standardization, and networks on unscaled numbers
- the share of the rows held out for early stopping (15 %) and the settings of the text encoders other than their size
- intervals come from the errors on held-out rows, not from a network or trees trained for quantiles; those exist for tables of numbers (`loss.h`, `gbdt.h`)

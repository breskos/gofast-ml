# Comparison with gopher-learn

What gofast-ml has of [gopher-learn](https://github.com/breskos/gopher-learn) v0.21.1, commit `82bc5d6c23f6228476cad06c4cf6319c8af3fa96`, package by package. "Equal" means compared with stored results of the reference; "own" means that the feature exists with decisions of its own, so results differ. The two libraries exchange no files.

| Area of gopher-learn | In gofast-ml | Missing |
| --- | --- | --- |
| `nn` | equal: layers, training, optimizers, schedules, custom losses, gradients, batch and layer normalization | training on several threads, text summary of a network |
| `gbdt` | equal: all losses, missing values, categories, monotone constraints, sampling, TreeSHAP | training on several threads |
| `linear`, `cluster`, `pca` | equal | |
| `evaluation` | equal | the printed tables (`WriteSummary` and the like); the command prints its own |
| `hoeffding`, `drift`, `anomaly` | equal, with saved state | |
| `online` | equal: `online_learner.h` | |
| `service` | equal over recorded runs | internal locking and snapshot folders; callers lock and save through hooks |
| `learn`, `encoders` | formats equal; encoders and loaders tested without reference data | |
| `tune` | equal for linear models; generic search for everything else | ready-made searches for trees and networks with given grids |
| `engine` | own: `gf_restart_fit` | its schedule of falling learning rates and its criteria |
| `auto` | own: folds and holdouts | macro F1, macro AUC and Brier score as the metric of the search, a limit for the training time |
| `model` | own: `records.h`, and `schema.h` with `pipeline.h` and `model.h` as parts | see below |
| `explain` | equal: permutation importance | |
| `onnx` | own export and import, checked in ONNX Runtime | names of classes and columns in the file, trees with sets of categories |
| `persist` | own files for every model | |
| `report` | HTML reports of the command | loss curves and the plan of a network in the report |
| command line | all commands | see below |

## Options for models on raw records

`gf_records_fit` and `gofast train` decide more on their own than `model.Train`. These settings have no counterpart yet:

- sizes of a network or of trees, learning rate and epochs (`-hidden`, `-epochs`, `-trees`, `-depth`, `-rate`); tuning chooses them
- the loss of a regression: absolute, Huber or squared (`-loss`)
- missing numbers and categories handled inside the trees on request (`-gaps`, `-categories`); the search compares both ways itself
- monotone constraints per column
- lags, windows and differences of any column chosen by hand (`-lags`, `-windows`, `-diffs`); only lags and a window of the target are found, from the step of the times
- weights per class, other than balanced ones
- ensembles of members chosen by hand

The parts can do all of this on tables of numbers: `gbdt.h`, `loss.h`, `series.h` and `ensemble.h`.

## Server

The server of `gofast` answers one request at a time; that of gopher-learn answers several at once.

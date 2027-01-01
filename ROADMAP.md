# Roadmap

> **Machine learning for tabular data and streams in pure C99 — no dependencies, no allocation, embeddable in any program.**

The goal is the feature set of [gopher-learn](https://github.com/breskos/gopher-learn) v0.21.1 in an independent library. There is no bridge between the two: files, interfaces and tools are gofast-ml's own.

Until v1.0.0 minor versions may change the API; every breaking change is listed in the [changelog](CHANGELOG.md).

## Overview

| Version | Theme | Status |
| --- | --- | --- |
| v0.1.0 | Foundation: reference data and tests for everything that exists | in progress |
| v0.2.0 | Networks and their files | in progress |
| v0.3.0 | Trees, in batches and online | in progress |
| v0.4.0 | Automatic model choice and ensembles | in progress |
| v0.5.0 | Production online learning | done, needs a release |
| v0.6.0 | Explanations, intervals and ONNX import | in progress |
| v0.7.0 | Command line and tools | in progress |
| v0.8.0 | Embedded systems | in progress |
| v1.0.0 | Stable API | planned |

What exists of the features of each gopher-learn release is in [docs/reference-releases.md](docs/reference-releases.md).

## v0.1.0 — Foundation

- Random streams, classic models, metrics, calibration, boosted trees, networks, splits and half-space trees equal to the reference: done
- Reference tests for online learning, column kinds and values: done
- At least 99 % line coverage with meaningful assertions, and damaged input for every reader: done
- CI on Linux and macOS with GCC and Clang, for both build profiles

## v0.2.0 — Networks and their files

- An epoch loop for batch-normalized networks: done
- The complete state of a training run in files
- Files for every kind of model on raw records: done

## v0.3.0 — Trees, in batches and online

- Boosted trees in model files and with every option on raw records: done
- Hoeffding trees with linear leaves, and forests that save in every state: done

## v0.4.0 — Automatic model choice and ensembles

- Cross-validated choice for tables of numbers with preprocessing fitted inside each fold, and a report that explains it: done
- The same from raw records, with the encoding chosen per column, lag features and tuning of the winner: done
- Settings, losses, constraints, class weights and ensembles of the caller, searches over grids, and several threads: done
- Files for chosen models and ensembles: done

## v0.5.0 — Production online learning

- Snapshots through hooks, and the state of a service in a file: done
- Forests in the service, and defined rules for concurrent use: done

## v0.6.0 — Explanations, intervals and ONNX import

- Contributions and intervals for models on raw records: done
- ONNX import of the documented subset: done
- Exported models checked in ONNX Runtime: done in CI
- Names of columns, classes and categories in the files, calibration, thresholds and sets of categories: done

## v0.7.0 — Command line and tools

- Train, evaluate, predict and serve from the command line: done
- HTML report, training doctor and stream simulator: done
- Online forests on raw records, for `train` and `serve -learn`: done
- Settings of the learners, losses, monotone columns and hand-made lags for `train`; several requests at a time: done

## v0.8.0 — Embedded systems

- A build with the Arm toolchain that runs on an emulated Cortex-M4F: done
- Code size per module, and benchmarks of training and prediction: done
- Measured latency and memory on a device

## v1.0.0 — Stable API

- No breaking changes without a new major version

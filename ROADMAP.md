# Roadmap

> **The models of gopher-learn in pure C99 — no dependencies, no allocation, embeddable in any program.**

gofast-ml follows [gopher-learn](https://github.com/breskos/gopher-learn) v0.21.1. A feature counts as done when tests compare it with the results of the reference. Later versions of gopher-learn are tracked separately.

Until v1.0.0 minor versions may change the API; every breaking change is listed in the [changelog](CHANGELOG.md).

## Overview

| Version | Theme | Status |
| --- | --- | --- |
| v0.1.0 | Foundation: reference data and tests for everything that exists | in progress |
| v0.2.0 | Networks and their files | planned |
| v0.3.0 | Trees, in batches and online | planned |
| v0.4.0 | Automatic model choice and ensembles | planned |
| v0.5.0 | Production online learning | planned |
| v0.6.0 | Explanations, intervals and ONNX import | planned |
| v0.7.0 | Command line and tools | planned |
| v0.8.0 | Embedded systems | planned |
| v1.0.0 | Stable API | planned |

What the port already has of each gopher-learn release is in [docs/reference-releases.md](docs/reference-releases.md).

## v0.1.0 — Foundation

- Random streams, classic models, metrics, calibration, boosted trees, networks, splits and half-space trees equal to the reference: done
- Reference tests for Hoeffding trees, online learning, the service, time series, encoders, parsers, schemas, pipelines, persistence and ONNX export
- At least 99 % line coverage with meaningful assertions, and fuzz tests for every reader
- CI on Linux and macOS with GCC and Clang, for both build profiles

## v0.2.0 — Networks and their files

- An epoch loop for batch-normalized networks
- The complete state of a training run in files that both libraries read
- The full gopher-learn model format for networks and linear models

## v0.3.0 — Trees, in batches and online

- Boosted trees with every option on raw records, and in the full model format
- Hoeffding trees with linear leaves, and forests that save in every state

## v0.4.0 — Automatic model choice and ensembles

- Cross-validated choice from raw records with preprocessing fitted inside each fold
- Saved ensembles, and a report that explains the choice

## v0.5.0 — Production online learning

- Snapshots, and service state exchanged with gopher-learn
- Forests in the service, and defined rules for concurrent use

## v0.6.0 — Explanations, intervals and ONNX import

- Contributions and intervals for models on raw records
- ONNX import of the documented subset, and exported models checked in a runtime

## v0.7.0 — Command line and tools

- Train, evaluate, predict and serve from the command line
- HTML report, training doctor and stream simulator

## v0.8.0 — Embedded systems

- Builds and tests on real toolchains and devices
- Measured latency, memory and binary size, and a benchmark against gopher-learn on the same machine

## v1.0.0 — Stable API

- No breaking changes without a new major version

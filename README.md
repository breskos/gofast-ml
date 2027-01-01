# gofast-ml

[![C](https://github.com/breskos/gofast-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/breskos/gofast-ml/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

Machine learning for tabular data and streams in pure C99, with no dependencies outside the standard library: from raw records to a model that runs inside your program, keeps learning from what it sees and fits on small devices. The library never allocates memory and starts no threads of its own; the caller owns every buffer and may lend threads.

gofast-ml is in early development and has no release yet. The [implementation status](docs/implementation-status.md) says which modules are verified and which only exist; the [roadmap](ROADMAP.md) says what comes next.

Verified:

- The same seed gives the same model on every platform: random streams, weights, shuffles, dropout masks, folds and samples
- Gradient-boosted decision trees: histogram-based, for regression, quantiles and classification, with monotone constraints, missing values and sets of categories in the splits, sampling, early stopping, importance and TreeSHAP
- Feed-forward networks with sigmoid, tanh, ReLU, linear and softmax activations, SGD, momentum and Adam, dropout, layer and batch normalization (with batch renormalization), learning rate schedules and early stopping
- Custom losses for networks: absolute error, Huber, quantiles, the Gaussian likelihood, or any loss given as its gradient at the outputs; gradients with respect to the inputs and to every parameter
- Linear and logistic regression, k-means clustering and PCA
- Evaluation: confusion matrix, precision, recall, F1, balanced accuracy, ROC-AUC, log loss, Brier score, reliability, RMSE, MAE and R²
- Platt and isotonic calibration, and decision thresholds for a goal such as at most 5 % false alarms
- Stratified splits and folds, cross-validated searches over settings of linear models, trees and networks, repeated training that keeps the best, and permutation feature importance
- Values hidden in text: the kind of a column and the features of dates, durations, prices, units, lists, coordinates, levels, emails, URLs, IP addresses, phone numbers and postal codes, over more than 16000 values
- Online networks that learn from a stream: predicted before learned, with a window or reservoir of samples, drift detection, retraining and a file that goes on where it stopped
- Online trees: Hoeffding trees and adaptive random forests that learn one sample at a time with bounded memory and replace a tree after a drift, with drift detection by ADWIN and Page-Hinkley
- Anomaly detection in a stream: Half-Space Trees that learn one record at a time with bounded memory
- A production online learning service for networks and forests: delayed feedback and corrections by event ID, experience replay, outlier filter, drift reaction, exploration, guardrail with automatic rollback, version history and saved state

Tested on data with a known structure and by round trips, without reference results:

- Automatic model choice from raw records or numbers: the kind of every column is detected, encodings are compared, and linear models, trees, networks and their ensembles compete on the same folds, with missing values, categories, class weights for a rare class, folds in time order, lags, tuning, calibration, intervals and a decision threshold; the best fit for accuracy, size, speed or simplicity wins
- Your own settings instead: sizes, losses, monotone columns, class weights, candidates and ensembles by hand, and lags, windows and differences of any column
- Online forests on raw records: trained on a file, they go on learning record by record, in a program or behind the HTTP server
- Shapley values for any chosen model, and files that hold a model of any kind with its whole preprocessing
- Time series features, forecasts that feed themselves, and intervals from errors or learned as quantiles
- CSV and LIBSVM loaders, encoders with Unicode, and JSON files for networks, trees, classic models, scalers and optimizers, read with tens of thousands of damaged documents
- ONNX: export of single learners and chosen models with their calibration, threshold and the names of columns, classes and categories, import of tabular models in the form that converters for PyTorch, scikit-learn, LightGBM and XGBoost write; every kind of exported model is run in ONNX Runtime
- A training doctor for networks
- Searches, trees, networks and the HTTP server on several threads, with the same result for any number of them
- The [`gofast` command](docs/cli.md): automatic choice, training, evaluation, prediction and explanations on CSV files, an HTTP server that can keep learning, a stream comparison and HTML reports

## Install

```sh
git clone https://github.com/breskos/gofast-ml
cd gofast-ml
make                 # build/libgofast.a
make HOSTED=0        # build/embedded/libgofast.a, without parsers, JSON, raw records and threads
make cli             # build/gofast, the command line program (POSIX)
```

Or with CMake: `cmake -S . -B build && cmake --build build`, and `-DGOFAST_HOSTED=OFF` for the embedded profile. Include the headers from `include` and link `libgofast` and, where the platform needs them, `libm` and POSIX threads (`-pthread`).

## Quickstart

On the command line, with generated orders whose dates, prices and weights hide in text:

```sh
./build/gofast try orders -save orders.csv -out orders.gf   # compares encodings and models
./build/gofast predict orders.gf orders.csv -comma ';'      # predictions as CSV
./build/gofast serve orders.gf                              # the same over HTTP
```

In C, fit a linear regression. Every function that needs working memory has a query for its size:

```c
#include <gofast/linear.h>
#include <stdio.h>

int main(void) {
    double x[] = {1, 2,  2, -1,  3, 0,  4, 3,  -1, 4}; /* 5 rows, 2 features */
    double y[] = {2, 3, 6, 5, -2};
    double weights[2], bias, scratch[32], prediction;
    size_t need;

    if (gf_linear_fit_workspace(2, &need) != GF_OK || need > 32) return 1;
    if (gf_linear_fit(x, 10, y, 5, 5, 2, 0.1, weights, &bias, scratch, 32) != GF_OK) return 1;
    if (gf_linear_predict(weights, 2, bias, x, 2, &prediction) != GF_OK) return 1;
    printf("y = %.2f a %+.2f b %+.2f, first row %.2f\n", weights[0], weights[1], bias, prediction);
    return 0;
}
```

Every function returns a `gf_status`; `gf_status_string` turns it into text. The headers say who owns which buffer and what an error may leave behind.

## Automatic model choice

Not sure whether your data needs a linear model, trees or a network? Let them compete. Everything happens in one block of memory, and the model stays at its start:

```c
#include <gofast/auto_fit.h>

/* rows x features numbers, NaN where a value is missing; targets are class indices */
gf_status choose(const double *inputs, const double *targets, size_t rows, size_t features, size_t classes,
                 void *memory, size_t bytes, gf_auto_model *model, gf_auto_fit_report *report) {
    gf_auto_data data = {0};
    gf_auto_config config = {0};
    size_t need;

    data.inputs = inputs; data.targets = targets;
    data.rows = rows; data.features = features; data.classes = classes;
    config.goal = GF_AUTO_SIZE; /* the smallest model that is about as good as the best */
    if (gf_auto_fit_memory(&data, &config, &need) != GF_OK || need > bytes) return GF_BUFFER_TOO_SMALL;
    return gf_auto_fit(&data, &config, memory, bytes, model, report);
}
```

The report lists every candidate with its score, size and latency, and why it was or was not chosen. For records of text, such as the rows of a CSV file, `gf_records_fit` in [`records.h`](include/gofast/records.h) does the same and chooses the encoding of every column as well.

## Embedded systems

Train on a computer, predict on the device. A float32 network in the `GLN1` format is read in place:

```c
#include <gofast/gofast.h>

/* model and size come from flash; the arrays fit a network with 2 inputs and 2 outputs */
int classify(const void *model, size_t size, const float input[2], size_t *label) {
    gf_network32 net;
    float scratch[16];

    if (gf_network32_open(&net, model, size) != GF_OK || net.scratch_floats > 16) return 0;
    return gf_network32_classify(&net, input, 2, label, scratch, 16) == GF_OK;
}
```

The embedded profile still needs the memory and math functions of the C library. `make embedded-size` compiles it for a Cortex-M4 and prints the code size of every module: 2 KB for the module above, 310 KB for everything. `make device` trains and runs models on an emulated Cortex-M4F with 4 MB of memory and compares the results with the same program on your computer. Measurements on a real board are still missing.

## Headers

| Header | Purpose |
| --- | --- |
| [`gofast.h`](include/gofast/gofast.h) | Status codes, float32 networks in the `GLN1` format |
| [`nn.h`](include/gofast/nn.h), [`batch_network.h`](include/gofast/batch_network.h), [`batchnorm.h`](include/gofast/batchnorm.h), [`loss.h`](include/gofast/loss.h) | Networks: create, train, predict, custom losses, batch normalization |
| [`gbdt.h`](include/gofast/gbdt.h) | Gradient-boosted decision trees and TreeSHAP |
| [`linear.h`](include/gofast/linear.h) | Linear (ridge) and logistic regression |
| [`cluster.h`](include/gofast/cluster.h), [`pca.h`](include/gofast/pca.h) | k-means clustering and principal component analysis |
| [`evaluation.h`](include/gofast/evaluation.h), [`calibration.h`](include/gofast/calibration.h) | Metrics, calibration and decision thresholds |
| [`split.h`](include/gofast/split.h), [`tune.h`](include/gofast/tune.h), [`grid.h`](include/gofast/grid.h), [`auto_fit.h`](include/gofast/auto_fit.h), [`auto.h`](include/gofast/auto.h), [`ensemble.h`](include/gofast/ensemble.h) | Splits and folds, search, automatic model choice, voting and stacking |
| [`records.h`](include/gofast/records.h) | Automatic model choice from raw records, with explanations and files |
| [`doctor.h`](include/gofast/doctor.h) | Training doctor, repeated training |
| [`explain.h`](include/gofast/explain.h), [`interval.h`](include/gofast/interval.h) | Permutation feature importance, prediction intervals |
| [`hoeffding.h`](include/gofast/hoeffding.h) | Decision trees and adaptive random forests that learn from a stream |
| [`drift.h`](include/gofast/drift.h), [`anomaly.h`](include/gofast/anomaly.h) | Concept drift detection, anomaly detection with Half-Space Trees |
| [`online_learner.h`](include/gofast/online_learner.h), [`online.h`](include/gofast/online.h), [`event.h`](include/gofast/event.h), [`service.h`](include/gofast/service.h) | Online learning, delayed feedback, replay, guardrails and rollback |
| [`series.h`](include/gofast/series.h) | Time series features and forecasts |
| [`csv.h`](include/gofast/csv.h), [`parse.h`](include/gofast/parse.h), [`encoder.h`](include/gofast/encoder.h), [`scaler.h`](include/gofast/scaler.h) | Loaders, encoders and scaling |
| [`formatted.h`](include/gofast/formatted.h), [`datetime.h`](include/gofast/datetime.h), [`ordinal.h`](include/gofast/ordinal.h), [`ip.h`](include/gofast/ip.h), [`structured.h`](include/gofast/structured.h) | Values hidden in text |
| [`schema.h`](include/gofast/schema.h), [`pipeline.h`](include/gofast/pipeline.h), [`model.h`](include/gofast/model.h) | Raw records in, predictions out |
| [`persist.h`](include/gofast/persist.h), [`onnx.h`](include/gofast/onnx.h) | JSON persistence, ONNX export and import |
| [`text.h`](include/gofast/text.h) | Metrics and networks as printed tables |
| [`parallel.h`](include/gofast/parallel.h), [`threads.h`](include/gofast/threads.h) | Threads that the caller lends, and a pool of them |
| [`random.h`](include/gofast/random.h) | Reproducible random streams |

## Documentation

- [The `gofast` command](docs/cli.md)
- [Implementation status](docs/implementation-status.md): what is verified, what is missing, quality gates
- [Comparison with gopher-learn](docs/reference-releases.md)
- [Reference data](tests/fixtures/README.md): where the expected results of the tests come from
- File formats: [events](docs/event-state.md), [models, pipelines and online learners](docs/model-files.md), [chosen models](docs/auto-model.md), [ONNX](docs/onnx-import.md)
- Examples: [online service](examples/online_service.c), [raw records](examples/raw_records.c); build them with `make examples`
- [Contributing](CONTRIBUTING.md), [changelog](CHANGELOG.md), [security policy](SECURITY.md)

## License

[Apache License 2.0](LICENSE). gofast-ml has the feature set of [gopher-learn](https://github.com/breskos/gopher-learn) and is an independent library: it shares no code, files or interfaces with it. The Unicode and random number tables carry the BSD-style license of the Go project; see [NOTICE](NOTICE) and [licenses/go.txt](licenses/go.txt).

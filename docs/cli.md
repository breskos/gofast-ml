# The gofast command

`gofast` trains, compares, evaluates and serves models on CSV files. It is one program without dependencies, written in C99 and POSIX; the library itself needs neither POSIX nor a heap.

```sh
make cli                      # build/gofast
make install PREFIX=~/.local  # the command, the library and its headers
```

## Quick start

`try` generates a data set and lets `auto` choose a model for it:

```sh
gofast try orders -save orders.csv -out orders.gf -report orders.html
gofast evaluate orders.gf orders.csv -comma ';'
gofast predict orders.gf new.csv -comma ';' > predictions.csv
gofast serve orders.gf
```

## Commands

| Command | Purpose |
| --- | --- |
| `auto <data.csv> -target <column>` | compares encodings and models, saves the best fit |
| `train <data.csv> -target <column>` | trains one kind of model (`-learner linear`, `trees`, `network` or `forest`) and measures it on held-out rows |
| `evaluate <model.gf> <data.csv>` | measures a model on labeled data |
| `predict <model.gf> <data.csv>` | writes predictions, class probabilities and intervals as CSV |
| `explain <model.gf> <record.json>` | shows what every column contributed to a prediction |
| `doctor <model.gf> <data.csv>` | looks for reasons why a network does not learn |
| `export <model.gf>`, `import <model.onnx>` | writes and reads [ONNX](onnx-import.md) |
| `serve <model.gf>` | answers predictions over HTTP |
| `stream <data.csv> -target <column>` | replays a stream and compares a fixed model, regular retraining and an online forest |
| `datasets`, `try <data set>` | generated data sets with a known structure |

`gofast <command> -h` lists the options. Options may stand before or after the files. The status is 0 after success and 2 after an error.

## Automatic choice

`auto` detects the kind of every column (numbers, dates, durations, prices and weights with units, levels, emails, URLs, addresses, lists, text), leaves out IDs and columns with a single value, compares encodings column by column, and then lets linear models, trees, networks, votes and stacks compete on the same folds.

- `-goal balanced` takes the simplest model within one standard deviation of the best; `accuracy`, `speed` and `size` do what they say, within `-max-size`, `-max-latency` and `-budget`.
- A complete date column orders the records, so that every fold is scored on later records. `-time -` turns that off, `-gap 30d` leaves out a period before every test part, and for a regression with a regular step earlier values of the target join as candidates (`linear-lags`, `trees-lags`); `-entity` tells several series apart.
- `-threshold max-false-positive-rate=0.01` and the like choose the decision threshold of two classes, `-positive` names the class to find.
- The same seed gives the same choice, except with `-budget`, `-max-latency` or `-goal speed`, which depend on the clock.

`-report report.html` writes one HTML file without scripts: the candidates, the columns, the quality on held-out rows and the importance of the columns.

## Server

```sh
gofast serve churn.gf -addr 127.0.0.1:8080
curl -d '{"plan": "Basic", "age": 41}' http://127.0.0.1:8080/predict
```

| Request | Answer |
| --- | --- |
| `POST /predict` | a record, or `{"records": [...]}` for a batch, where a bad record gets an error entry |
| `POST /explain` | the contributions of the columns |
| `POST /feedback` | with `-learn`: `{"id": "...", "label": "..."}` or `"value"`, trains on the outcome of an earlier prediction |
| `POST /observe`, `POST /forecast` | models with earlier values: known rows, and predictions that build on each other |
| `GET /model`, `GET /stats`, `GET /health` | the columns, counters, and `ok` |

`train -learner forest` reads the rows once in their order and reports how well each was predicted before it was learned. Such a forest finds changes of the data itself and replaces its trees.

With `-learn`, a network or a forest keeps learning from feedback: a shadow copy trains, a network with replayed samples, and goes live only if it does as well as the live one on a rolling holdout. `-save` writes every version to a model file and `-state` keeps pending predictions and replay across restarts. `-anomaly 0.01` flags about this share of the records as unusual.

The server takes one request at a time, up to 8 MB, and closes the connection after the answer. It has no encryption and no login: it listens on 127.0.0.1 by default, and anything beyond that belongs behind a proxy.

## Limits

- Models are files of gofast-ml ([format](auto-model.md)); they are not JSON.
- `serve -learn` works with a single network or a forest, not with boosted trees, linear models, ensembles or time series.
- Files are read into memory as a whole.

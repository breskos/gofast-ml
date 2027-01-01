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
- The same seed gives the same choice, except with `-budget`, `-max-latency`, `-max-train` or `-goal speed`, which depend on the clock.

`-report report.html` writes one HTML file without scripts: the candidates, the columns, the quality on held-out rows and the importance of the columns; for a network also its layers, the losses of every epoch and what the doctor finds. `evaluate -details` prints every metric of every class, `explain -json` writes JSON.

## Settings

`train` compares the built-in sizes of a learner, unless a setting is given; then it trains one model with it.

| Learner | Settings |
| --- | --- |
| network | `-hidden 64x32`, `-epochs`, `-batch`, `-rate`, `-activation tanh`, `relu` or `sigmoid`, `-dropout`, `-layer-norm true`, `-decay`, `-loss squared`, `absolute` or `huber=1.5`, `-scale standardize`, `min-max` or `none`, `-validation`, `-patience` |
| trees | `-trees`, `-depth`, `-rate`, `-min-leaf`, `-subsample`, `-l2`, `-loss squared` or `absolute`, `-validation`, `-patience`, `-gaps trees` and `-categories trees`, which leave missing values and categories to the trees |
| linear | `-l2` |

`-validation 0.25` holds out a quarter of the training rows to stop early, by class or the latest in time, instead of 15 %; with 0 all rows train. `-patience` is the number of epochs (10) or rounds (20) without progress.

For `train` and `auto`:

- `-interval 0.9` sets the probability of the interval of a regression (0.8). By default it comes from the errors on other folds and is equally wide for every row. With `-interval-from model` trees and networks learn the two quantiles, so the interval is wide where the data is uncertain. If the learned interval is more than ten points off the share it should hold, or breaks a limit, the errors are used, and the output says so. Trees on few rows or with little noise often hold too little.
- `-candidates "linear; trees depth=3 trees=100; network hidden=64x32"` replaces the built-in candidates, and `-ensemble voting` or `stacking` combines all of them (`vote=2` weighs one).
- `-monotone income=+1,debt=-1` keeps the prediction rising or falling with a column; only trees compete then.
- `-class-weights fraud=20` weighs the rows of a class.
- `-lags demand=1,24,168`, `-diffs temperature=1` and `-windows demand=mean:24,max:7d` add earlier values, changes and statistics (`mean`, `min`, `max`, `std`) of any column with numbers, per `-entity` and in the order of `-time`. A window counts rows, or a period: `d`, `h`, `m`, `s`, and `t` for the units of a numeric time.
- `-metric` takes `accuracy`, `balanced-accuracy`, `macro-f1`, `macro-auc`, `log-loss`, `brier`, `rmse`, `mae` and `r2`; `-max-train 30s` limits the training time on all rows; `-calibration platt` or `isotonic` takes one in any case.
- `-threads` sets the number of threads, one per processor by default. The result does not depend on it.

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

`-snapshots folder` keeps a file of each of the last four versions.

The server answers 8 requests at the same time (`-threads`), so a slow client does not hold up others; predictions that learn or look for anomalies take turns. It takes requests up to 8 MB and closes the connection after the answer. It has no encryption and no login: it listens on 127.0.0.1 by default, and anything beyond that belongs behind a proxy.

## Limits

- Models are files of gofast-ml ([format](auto-model.md)); they are not JSON.
- `serve -learn` works with a single network or a forest, not with boosted trees, linear models, ensembles or time series.
- Files are read into memory as a whole.

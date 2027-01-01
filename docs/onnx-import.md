# ONNX

## Export

`gf_onnx_dense_write`, `gf_onnx_linear_write`, `gf_onnx_logistic_write`, `gf_onnx_batch_network_write` and `gf_onnx_gbdt_write` write single learners, `gf_onnx_auto_write` a chosen model on numbers with its scaling, calibration and decision threshold, and `gf_records_onnx_write` a model on raw records. On the command line: `gofast export model.gf -out model.onnx`.

Every file has one input, `input`, float32 `[N, inputs]`. The outputs:

| Model | Outputs |
| --- | --- |
| values | `value` `[N, 1]` |
| classes | `probabilities` `[N, classes]` and `label` `[N]`, the int64 index of the class |
| networks without class names | `output` `[N, outputs]` |
| raw scores of trees | `scores` `[N, outputs]` |

The names are in the metadata of the file, so its user knows the order of columns and classes:

| Key | Content |
| --- | --- |
| `features` | JSON list of the columns, in the order of the input |
| `labels` | JSON list of the classes, in the order of the probabilities |
| `target` | name of the target |
| `categories` | JSON list with one list per input: the values of its codes, empty for numbers |
| `gofast-ml`, `calibration`, `scores` | kind of model, and what the reader needs to restore a calibration |

```python
session = onnxruntime.InferenceSession("model.onnx")
names = session.get_modelmeta().custom_metadata_map
columns, classes = json.loads(names["features"]), json.loads(names["labels"])
probabilities, label = session.run(["probabilities", "label"], {"input": x})
print(classes[label[0]])
```

A column of categories that trees split by sets takes the position of its value in `categories`, and NaN for an unknown one. Such trees are written as `TreeEnsemble` with `BRANCH_MEMBER` (`ai.onnx.ml` 5, IR 10), which needs a recent runtime; all other files use opset 17, `ai.onnx.ml` 3 and IR 8. Lags are inputs of their own, named like `sales lag 7`.

Everything is computed in float32, so a score within rounding of a decision threshold may get the other label. Fills of missing values are not in the graph: it needs every input, except for trees that take missing values themselves (`-gaps trees`). Ensembles, online forests, missing-value indicators, categories outside of trees and columns that are read from text, such as dates, have no place in these graphs; such models are refused.

## Import

`gf_onnx_read` reads one profile of tabular models, as converters for PyTorch, scikit-learn, LightGBM and XGBoost write them, and refuses every other graph with a reason and the operator it is about:

- one float or double input `[N, features]`, all weights inside the file;
- the only float output, or the one named `probabilities`, `value` or `output`; a `ZipMap` is passed through, label outputs are left out;
- a chain of operators in which every other input is a constant: optional scaling (`Sub`, `Add`, `Mul`, `Div`, `Scaler`, `BatchNormalization`), one learner, and optional scaling of a value;
- as learners, dense layers (`Gemm`, or `MatMul` with `Add`, `LayerNormalization` with epsilon 1e-5, `BatchNormalization`, `Relu`, `Tanh`, `Sigmoid`, a final `Softmax`), `LinearRegressor`, `LinearClassifier`, `TreeEnsembleRegressor` and `TreeEnsembleClassifier` with the comparisons `<=`, `<`, `>=` and `>`, and `TreeEnsemble` with these, equality and sets;
- for two classes also one sigmoid output `p` with `Concat(1 - p, p)`.

Scaling is folded into the learner. A tree threshold becomes the largest double that rounds to it as a float32, so that a double input takes the branch that a runtime takes with its float32 input. One-vs-rest probabilities and raw scores of classifiers are refused, since they would be read as something else.

Names in the metadata are read as listed above; text of other tools under the same keys that is no fitting list is left alone. `gofast import -names a,b,c -labels x,y -target z` supplies or replaces them. Not read: tensors in other files.

`make onnx-models` writes a file for every kind of model, 38 in all, and `tools/onnxruntime/check.py` runs them in ONNX Runtime and compares probabilities, labels and names; CI does both. The tests read exported files back, and read files that are built byte by byte in the form of other converters.

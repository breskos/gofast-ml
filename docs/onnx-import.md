# ONNX

## Export

`gf_onnx_dense_write`, `gf_onnx_linear_write`, `gf_onnx_logistic_write`, `gf_onnx_batch_network_write` and `gf_onnx_gbdt_write` write single learners, `gf_onnx_auto_write` an automatically chosen model with its scaling folded in. The files are ONNX IR 8 with opset 17 (and opset 3 of `ai.onnx.ml` for trees) and compute in float32. Categories, missing-value indicators, ensembles, calibration and thresholds have no place in these graphs; such models are refused.

## Import

`gf_onnx_read` reads one profile of tabular models, as converters for PyTorch, scikit-learn, LightGBM and XGBoost write them, and refuses every other graph with a reason and the operator it is about:

- one float or double input `[N, features]`, all weights inside the file;
- the only float output, or the one named `probabilities`, `value` or `output`; a `ZipMap` is passed through, label outputs are left out;
- a chain of operators in which every other input is a constant: optional scaling (`Sub`, `Add`, `Mul`, `Div`, `Scaler`, `BatchNormalization`), one learner, and optional scaling of a value;
- as learners, dense layers (`Gemm`, or `MatMul` with `Add`, `LayerNormalization` with epsilon 1e-5, `BatchNormalization`, `Relu`, `Tanh`, `Sigmoid`, a final `Softmax`), `LinearRegressor`, `LinearClassifier`, `TreeEnsembleRegressor` and `TreeEnsembleClassifier` with the comparisons `<=`, `<`, `>=` and `>`;
- for two classes also one sigmoid output `p` with `Concat(1 - p, p)`.

Scaling is folded into the learner. A tree threshold becomes the largest double that rounds to it as a float32, so that a double input takes the branch that a runtime takes with its float32 input. One-vs-rest probabilities and raw scores of classifiers are refused, since they would be read as something else.

Not read: `TreeEnsemble` of `ai.onnx.ml` opset 5, tensors in other files, and names of features in the metadata; `gofast import -names a,b,c` supplies them.

The exported files have not been run in ONNX Runtime yet. The tests read them back and compare the predictions, and read files that are built byte by byte in the form of other converters.

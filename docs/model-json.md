# Model JSON

`gf_raw_model_json_write` saves a model on raw records together with its preprocessing as one JSON document, and `gf_raw_model_json_read` restores it into arrays of the caller. `gf_raw_model_json_size` returns the size first. The functions belong to the hosted profile.

The model is a linear regression or a multinomial logistic classifier. Its columns may be numbers, formatted numbers, booleans, durations, vectors of at least two numbers, or coordinates. Formatted numbers keep their decimal separator and a fixed unit or unit family. A missing-value indicator next to its column and the fill values are kept, as is an input scaler. The caller supplies the scaling method, the names of the input fields and the name of the target, which must not be an input.

Calibration, thresholds, target scaling, feature permutations, text and structured columns, and other predictors are rejected with an error, never dropped silently. The document ends with a newline and has no NUL byte.

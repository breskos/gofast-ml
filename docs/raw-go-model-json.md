# Go model JSON interchange: scalar numeric subset

`gf_raw_model_go_json_size` and `gf_raw_model_go_json_write` emit a
gopher-learn `model` envelope at version 2. `gf_raw_model_go_json_read` reads
versions 2 and 3 of the same subset into caller-owned arrays. The output
ends in a newline and has no NUL terminator. These functions belong to the
hosted build profile.

The supported model is a regression linear model or a multinomial logistic
classifier. Pipeline columns may be numeric, formatted numeric, boolean,
duration, vectors of at least two numbers or latitude/longitude coordinates.
Formatted numeric columns preserve a decimal
separator, a fixed unit or one of the supported unit families. An adjacent
missing-indicator column for the same input field
becomes the Go column's `indicator` flag. Missing-value imputation becomes its
`fill` value, or `fills` for a vector or coordinate. An optional input scaler is preserved, with the method supplied
by the caller because the C pipeline stores only offsets and factors. The
caller also supplies input field names and a target field name. Target fields
can appear among `field_names` but must not be a model input.

Calibration, thresholds, target scaling, feature permutations, textual or
structured columns and other predictors are rejected. The writer emits no
training report for a logistic model: Go requires `iterations` and
`converged`, so they are set to zero and false. This subset was checked by
loading exported linear and logistic examples with the pinned Go reference's
`persist.ReadModel`, then loading documents written back by Go's
`persist.WriteModel` into C. Predictions were checked for plain linear,
scaled logistic, imputed linear models with a missing indicator, formatted
numbers with a fixed unit or family conversion, imputed two-component
vectors and coordinates. The
importer rejects unsupported model components and column formats; it does
not imply full-model JSON parity.

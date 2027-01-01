# Files of automatically chosen models

`gf_auto_model_write` saves a model on numbers and `gf_records_write` a model on raw records with its whole preprocessing. The formats are binary and little-endian; both start with 8 bytes of magic and end with the CRC-32 (IEEE) of everything before it. A reader refuses a file with a wrong checksum, sizes that do not fit, children of a tree node that do not lie behind it, numbers that are not finite, or bytes left over. Reading allocates nothing: `gf_auto_model_open` and `gf_records_open` check a file and report the memory that the model needs.

Sizes are unsigned 64-bit numbers, flags and enumerations one byte, node fields 32 bits, values IEEE 754 binary64. An array has no length of its own; the sizes before it say how long it is. A text is a size and its bytes.

## `GFAUTO1\n`

| Part | Content |
| --- | --- |
| header | features, classes (0 for values), number of members (1 to 8) |
| each member | learner, native flag, input columns, encoded width; unless native: fill (NaN leaves gaps to the trees), mean, factor, codes and indicator per column; averages of the encoded features; mean and scale of the target; then the learner |
| linear | weights by class, biases |
| trees | base, loss, quantile, best loss, number of trees; per tree the counts, nodes and category codes |
| network | number of layers; per layer outputs, activation, normalization flag, gain and shift, weights, biases |
| forest | settings, counters, random stream; per member its errors, tree, background tree and drift detectors ([details](model-files.md)) |
| with several members | stacking flag, then the weights of the vote or the coefficients of the stack |
| end | calibration, threshold, interval (0 none, 1 from errors, 2 learned) with its two offsets; then, for trees with a learned interval, the trees of the low and the high quantile. A network with one has three outputs: value, low, high |

## `GFRECS1\n`

The fields of the record with their names, the target, the columns for time and series, the class names, the features from earlier records with the columns they use and the rows to keep per series, and for every input its field, encoding, width, detected format and vocabulary. The content of a `GFAUTO1` file follows, without its magic and checksum.

A new version of a format gets a new magic; files are not converted.

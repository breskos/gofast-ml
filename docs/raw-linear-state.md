# Native raw linear model checkpoint, version 1

This format preserves a regression linear model with its scalar numeric
pipeline, optional input scaler and optional target scaler. Supported column
kinds are number, boolean, duration and missing indicator. Feature permutations, text encoders,
structured fields, classifiers and Go full-model JSON are outside this format.
The model and pipeline arrays are caller-owned on read, with no heap or file
I/O. The input must not overlap destination storage.

Every integer is an unsigned 64-bit little-endian value. Floating-point values
are IEEE 754 binary64, encoded as little-endian bits. The implementation
requires a 64-bit binary64 C `double`.

The 48-byte header contains the magic `GFRL`, version byte 1 and three zero
bytes, followed by the column count, flags, target-scaler offset,
target-scaler factor and linear bias. Flag bit 0 means the input scaler is
present; bit 1 means the target scaler is present. All other bits are invalid.

Each column is 32 bytes: input-column index, numeric column-kind enum, impute
flags and imputed binary64 value. Impute flag bits 0 and 1 select empty and
missing-value imputation, respectively. All other bits are invalid. The column
records are followed by one binary64 weight per column. If flag bit 0 is set,
the weights are followed by one offset and then one factor per column.

Input length, dimensions, numeric values and factors are validated before
destination arrays or descriptors are modified. The format has no checksum or
authentication; applications must provide integrity and version management as
needed. It is not a gopher-learn interchange format.

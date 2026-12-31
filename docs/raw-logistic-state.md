# Native raw logistic model checkpoint, version 1

This format stores a multinomial logistic classifier together with a scalar
numeric pipeline, optional input scaler, class labels and an optional binary
threshold. Supported column kinds are number, boolean, duration and missing
indicator. Calibration, feature permutations, text encoders and Go full-model
JSON are outside this format.

All integers are unsigned 64-bit little-endian. Floating-point numbers are
IEEE 754 binary64, encoded as little-endian bits. The 48-byte header holds the
eight-byte magic `GFRG` plus version byte 1 and three zero bytes, feature count,
class count, flags, threshold and total class-label byte count. Flag bit 0
indicates an input scaler; bit 1 indicates a binary threshold. Other bits are
invalid.

The header is followed by 32 bytes per scalar column: source field index,
column-kind enum, imputation bits and imputed binary64 value. Weights follow
in class-major order, then one bias per class. An optional scaler stores one
offset per feature followed by one factor per feature. Finally, one unsigned
64-bit length per class precedes the concatenated class-label bytes. Labels
are byte spans and need no NUL terminator.

The read function validates the entire document, including dimensions, finite
numbers, scaler factors, label lengths and duplicate labels, before changing
caller-owned destination arrays. The format has no checksum or authentication.
It is native to gofast-ml and is not a gopher-learn interchange format.

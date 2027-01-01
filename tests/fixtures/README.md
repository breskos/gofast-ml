# Reference data

The text files hold inputs and results of
[gopher-learn](https://github.com/breskos/gopher-learn) v0.21.1, commit
`82bc5d6c23f6228476cad06c4cf6319c8af3fa96`. The C tests compare the library
with them. The program that wrote them is not part of this repository, which
contains C only; the files are plain data and the tests need no Go toolchain.

Each line is one entry: a name, the number of values, then the values,
separated by single spaces. Matrices are row-major. Lines starting with `#`
are comments. `fixture_open` in [`tests/support.h`](../support.h) reads the
format. Values are printed with enough digits to restore the same binary64.

`formats.txt` holds texts instead of names and numbers: a line with `@` starts
a column with its name, kind and format, `+` is a value to detect the kind from,
and `?` a value with its features and text parts, or -1 if it is refused. Fields
are separated by tabs.

`*.gln` files are networks in gopher-learn's binary `GLN1` format.

The library reproduces the random streams of the reference (see
[`random.h`](../../include/gofast/random.h)), so seeded training is compared
directly. Tolerances only cover rounding: the order of additions differs in
places, for example where the reference works in parallel.

The data were computed without fused multiply-add, as the reference behaves on
amd64. On arm64 it fuses `a*b+c`, which changes the last bits; half-space
trees, whose cuts can fall exactly on the range of the data, show the effect.
The library is built with `-ffp-contract=off` for the same reason.

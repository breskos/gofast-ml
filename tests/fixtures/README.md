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

`*.gln` files are networks in gopher-learn's binary `GLN1` format.

Random streams differ between both libraries. Where training uses random
numbers, the data are chosen so that the result does not depend on them, or
the test compares quality instead of exact values.

# Contributing to gofast-ml

Thanks for your interest in gofast-ml! Contributions of all sizes are welcome: bug reports, documentation fixes, tests and new features.

## Scope

gofast-ml aims at the feature set of [gopher-learn](https://github.com/breskos/gopher-learn) v0.21.1 as an independent C library. Bindings to it or files shared with it are out of scope. Before working on a larger feature, check the [roadmap](ROADMAP.md) and the [implementation status](docs/implementation-status.md) and open an issue to discuss it.

## Ground rules

- **Standard library only.** ISO C99 and `libm`; the repository holds C code and data only.
- **The caller owns the memory.** The library does not allocate and starts no threads. A function that needs working memory has a query for its size.
- **Errors, not crashes.** Library code returns a `gf_status`, checks capacities, integer overflow and non-finite values, and never aborts on bad input.
- **Reproducible.** Anything random takes a seed and uses `gofast/random.h`.
- **Tested.** New code comes with tests of results, malformed input and limits. Compare with the [reference data](tests/fixtures/README.md) and state the tolerance. The goal is 99 % line coverage.
- **Documented.** Public headers say who owns which buffer and what an error may leave behind. User-visible changes go into [CHANGELOG.md](CHANGELOG.md) under "Unreleased".

## Development

```
make            # hosted library
make HOSTED=0   # embedded library
make test       # all tests
make sanitize   # tests with address and undefined behavior sanitizers
make coverage   # coverage report, needs Clang and the LLVM tools
make examples   # example programs
```

Every `src/*.c` belongs to the library and every `tests/test_*.c` is a test program; the build files find them. `make coverage` takes `llvm-cov` and `llvm-profdata` from `PATH` or, on macOS, from `xcrun`. It fails until the coverage goal is reached.

## CI

Every pull request runs the tests and sanitizers with GCC and Clang on Linux and macOS, the CMake build of both profiles, and the coverage check.

## Pull requests

1. Fork the repository and create a branch from `main`.
2. Keep the change focused: one feature or fix per pull request.
3. Run `make test sanitize` and `make HOSTED=0` before pushing.
4. Describe what changed and why in the pull request.

Branches are named after the roadmap version, for example `feat/v0.2-model-json`, `release/v0.2.0` or `docs/…`. Commit messages start with a [gitmoji](https://gitmoji.dev) and say what the change does: `:sparkles:` new feature, `:zap:` performance, `:bug:` fix, `:memo:` documentation, `:white_check_mark:` tests, `:bookmark:` release.

By contributing, you agree that your contributions are licensed under the [Apache License 2.0](LICENSE).

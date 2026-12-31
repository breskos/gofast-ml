# Changelog

## Unreleased

- Initial C99 implementation import with hosted and embedded build profiles.
- Documented supported subsets, format boundaries and the remaining work
  against gopher-learn v0.21.1.
- This is a draft development state, not a feature-complete or benchmarked
  release. See the [implementation status](docs/implementation-status.md).
- Added `gofast/random.h`. Seeded initialization, shuffles, dropout, sampling,
  folds, k-means, half-space trees and permutation importance now produce the
  results of gopher-learn for the same seed. Dropout functions take a
  `gf_random` instead of a `uint64_t` state.
- Boosted trees use single-precision gradients like the reference and can split
  nodes that hold one distinct value besides missing entries.
- `gf_random_split` always leaves a row on each side instead of failing.
- The cross-validated log loss limits probabilities at 1e-15.
- The library is built without fused multiply-add for equal results on all CPUs.
- Tests compare models, training runs, trees, metrics and searches with stored
  reference data. The build files discover sources and tests; helper programs
  are written in C.

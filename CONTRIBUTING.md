# Contributing to gofast-ml

Thank you for helping build a small, portable C machine-learning library.
The current target is behavioral parity with gopher-learn v0.21.1. The
[implementation status](docs/implementation-status.md) records supported
subsets and open gaps; the [roadmap](ROADMAP.md) groups them by release.

## Before opening a pull request

1. Keep changes focused. State the matching Go behavior or the intended C
   extension, and document unsupported cases in the public header.
2. Keep the embedded profile free of heap allocation, threads, filesystems
   and third-party runtime libraries. Pass storage and scratch buffers from
   callers; check capacities, ownership, integer overflow and non-finite data.
3. Add tests for successful paths, malformed inputs and boundary conditions.
   For Go compatibility, pin fixtures to the v0.21.1 tag and state numeric
   tolerances. The repository's release goal is at least 99% measured C
   library line coverage with meaningful assertions.
4. Update the README, implementation status and roadmap when behavior or
   compatibility changes. Do not claim a complete milestone based on a
   single API.

## Local checks

```sh
make
make HOSTED=0
make test
make sanitize
make coverage LLVM_COV="$(xcrun --find llvm-cov)" LLVM_PROFDATA="$(xcrun --find llvm-profdata)"
```

The final command shows the macOS/Xcode form. On other systems, install
compatible LLVM tools and pass their paths or put them in `PATH`. Coverage
currently fails its 99% gate; see the implementation status. CMake is also
supported, but its cross-platform builds still need validation.

The project uses ISO C99 with `-Wall -Wextra -Wpedantic -Werror` in the Make
build. Keep public API comments explicit about caller-owned memory and partial
output on failure. New code should compile in both relevant profiles and
avoid introducing unnecessary dependencies.

Open a draft pull request while compatibility, tests or device measurements
are still incomplete. Include the commands run and any failing gates in the
description.

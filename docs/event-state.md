# Event state checkpoint, version 1

The event-state API stores a bounded online service's pending predictions,
replay samples, holdout samples, first-feedback count and regression outlier
statistics in a caller-supplied byte buffer. It uses no filesystem, heap,
threads or external library. Save and restore the network, optimizer, task
configuration and label mapping separately. This native format is not the
JSON service state used by gopher-learn.

The caller provides a monotonic time at save and a monotonic time and elapsed
real time at restore. Pending lifetimes are stored relative to save time;
entries that expired during the elapsed time are discarded. The restored
pending TTL applies to subsequently created events. Destination buffers must
be initialized, have compatible dimensions and have sufficient capacity.
Restore validates the complete input before changing destination storage.
Do not share or mutate the state concurrently with these operations. The
checkpoint contains no checksum and does not authenticate its contents.

All integers are unsigned 64-bit little-endian, and floating-point values are
IEEE 754 binary64 encoded as little-endian bit patterns. The API requires a
64-bit binary64 C `double`. The 120-byte header contains:

| Offset | Value |
| --- | --- |
| 0 | Eight-byte magic: `GFES`, version byte `1`, three zero bytes |
| 8, 16, 24 | Input, prediction and target dimensions |
| 32, 40, 48 | Pending, replay and holdout record counts |
| 56, 64 | Pending sequence counter and TTL |
| 72, 80 | Replay and holdout random-generator states |
| 88, 96 | First-feedback count and value-statistics count |
| 104, 112 | Value-statistics mean and deviation |

Pending records contain an ID, sequence, remaining lifetime, input vector and
prediction vector. Replay records, followed by holdout records, contain an ID,
input vector and target vector. Both lists are stored oldest first. All vector
entries and lifetimes are binary64 values. Each ID must occur at most once
across all three lists; pending sequences must also be unique. Restore rejects
invalid data, duplicate IDs, trailing bytes and insufficient capacity. It
preserves RNG states and replay/holdout order, but does not restore a model,
drift detector, metrics, version history or event-ID generator.

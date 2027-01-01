# SPDX-License-Identifier: Apache-2.0
"""Runs the files of models.c in ONNX Runtime and compares the outputs.

Only for development; the library itself needs neither Python nor ONNX.
usage: check.py <folder>
"""
import pathlib
import sys

import numpy as np
import onnx
import onnxruntime

worst, failed, count = 0.0, 0, 0
for path in sorted(pathlib.Path(sys.argv[1]).glob("*.onnx")):
    lines = path.with_suffix(".txt").read_text().splitlines()
    name, inputs, outputs = lines[0].split()
    rows = np.array([[float(v) for v in line.split()] for line in lines[1:]])
    x, want = rows[:, : int(inputs)].astype(np.float32), rows[:, int(inputs):]
    assert want.shape[1] == int(outputs)
    try:
        onnx.checker.check_model(onnx.load(path), full_check=True)
        session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        found = session.run([name], {session.get_inputs()[0].name: x})[0].reshape(want.shape)
    except Exception as error:  # report every file, not only the first
        print(f"{path.stem:28} FAILED: {error}")
        failed += 1
        continue
    off = float(np.max(np.abs(found - want) / np.maximum(1, np.abs(want))))
    bad = not off < 1e-4  # the files hold 32-bit numbers
    print(f"{path.stem:28} largest difference {off:.1e}{'  FAILED' if bad else ''}")
    failed += bad
    worst, count = max(worst, off), count + 1
print(f"{count} models in ONNX Runtime {onnxruntime.__version__}, largest difference {worst:.1e}")
sys.exit(1 if failed or not count else 0)

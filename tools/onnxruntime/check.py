# SPDX-License-Identifier: Apache-2.0
"""Runs the files of models.c in ONNX Runtime and compares the outputs.

Only for development; the library itself needs neither Python nor ONNX.
usage: check.py <folder>
"""
import json
import pathlib
import sys

import numpy as np
import onnx
import onnxruntime

worst, failed, count = 0.0, 0, 0
for path in sorted(pathlib.Path(sys.argv[1]).glob("*.onnx")):
    lines = path.with_suffix(".txt").read_text().splitlines()
    name, inputs, outputs, *label = lines[0].split()
    rows = np.array([[float(v) for v in line.split()] for line in lines[1:]])
    x, want = rows[:, : int(inputs)].astype(np.float32), rows[:, int(inputs):]
    if label:
        want, classes = want[:, :-1], want[:, -1].astype(int)
    assert want.shape[1] == int(outputs)
    try:
        onnx.checker.check_model(onnx.load(path), full_check=True)
        session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        found = session.run([name], {session.get_inputs()[0].name: x})[0].reshape(want.shape)
        if label:
            chosen = session.run(["label"], {session.get_inputs()[0].name: x})[0]
            assert (chosen == classes).all(), f"{(chosen != classes).sum()} other labels"
        names = session.get_modelmeta().custom_metadata_map
        if "features" in names:
            assert json.loads(names["features"]) == ["größe", 'say "x"', "a\\b\tc", "Straße"], names["features"]
            assert names["target"] == "target"
            if name == "probabilities":
                assert json.loads(names["labels"]) == ["low", "mid", "high"][: want.shape[1]], names["labels"]
            if "categories" in names:
                assert json.loads(names["categories"])[0][:2] == ["red", "green"], names["categories"]
    except Exception as error:  # report every file, not only the first
        print(f"{path.stem:38} FAILED: {error}")
        failed += 1
        continue
    off = float(np.max(np.abs(found - want) / np.maximum(1, np.abs(want))))
    bad = not off < 1e-4  # the files hold 32-bit numbers
    print(f"{path.stem:38} largest difference {off:.1e}{'  FAILED' if bad else ''}")
    failed += bad
    worst, count = max(worst, off), count + 1
print(f"{count} models in ONNX Runtime {onnxruntime.__version__}, largest difference {worst:.1e}")
sys.exit(1 if failed or not count else 0)

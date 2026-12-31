"""Check line coverage of library sources from llvm-cov's JSON export."""
import json
import sys

data = json.load(sys.stdin)
summary = data["data"][0]["totals"]["lines"]
percent = summary["percent"]
print(f"Library line coverage: {percent:.2f}% (required: 99%)")
if percent < 99.0:
    sys.exit(1)

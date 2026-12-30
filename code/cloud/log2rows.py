#!/usr/bin/env python3
"""Turn the RESULT lines of a driver log into a results JSON, so a page can be built before a run has finished.

  python log2rows.py logs.txt out.json [chip-label]
"""
import json, sys

rows = []
for line in open(sys.argv[1], errors="replace"):
    if line.startswith("RESULT "):
        try:
            r = json.loads(line[7:])
        except ValueError:
            continue
        if r["hw"].endswith("smoke") or (len(sys.argv) > 3 and r["hw"] != sys.argv[3]):
            continue
        rows.append(r)
json.dump(rows, open(sys.argv[2], "w"), indent=1)
print(len(rows), "rows ->", sys.argv[2])

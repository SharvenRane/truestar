"""python scripts/roundonce_fast_record.py docs/data/roundonce_fast_sweep.json <logs...>

Collect the exhaustive sweep records printed by test_all_float32_inputs from logs into
docs/data/roundonce_fast_sweep.json (merging with an existing file)."""
import datetime
import json
import os
import sys

out, logs = sys.argv[1], sys.argv[2:]
data = {"about": "Exhaustive sweeps of the round once fast pair helpers (tests/test_roundonce_fast.py::"
                 "test_all_float32_inputs): every float32 input through the fast and the float64 form, bits "
                 "compared. Keyed by function, Triton dialect, SHA256 of the generated helper source "
                 "(roundonce.fast_source_sha256) and the Triton version.", "records": []}
if os.path.exists(out):
    data = json.load(open(out, encoding="utf-8"))
seen = {(r["function"], r["dialect"], r["source_sha256"], r["triton"], r["gpu"]) for r in data["records"]}
for path in logs:
    day = datetime.date.fromtimestamp(os.path.getmtime(path)).isoformat()
    for line in open(path, encoding="utf-8", errors="replace"):
        i = line.find('{"function"')
        if i < 0:
            continue
        rec = json.loads(line[i:].strip())
        rec["date"] = day
        rec.pop("seconds", None)
        key = (rec["function"], rec["dialect"], rec["source_sha256"], rec["triton"], rec["gpu"])
        if key not in seen:
            seen.add(key)
            data["records"].append(rec)
with open(out, "w", encoding="utf-8", newline="\n") as fh:
    json.dump(data, fh, indent=1)
    fh.write("\n")
print(len(data["records"]), "records")
for r in data["records"]:
    print(r["function"], r["dialect"], r["gpu"], r["triton"], r["differences"], r["source_sha256"][:12])

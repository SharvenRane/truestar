"""Count the fingerprint rows whose output hashes agree across the files in this folder.

usage: python count_rows.py            (prints both tables of README.md)
Only the standard library is needed.
"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def hashes(doc, arm):
    out = {}
    for group in doc["groups"]:
        if group["arm"] != arm:
            continue
        if group.get("error"):
            raise SystemExit(f"{group['case']} {group['dtype']} {arm}: {group['error']}")
        for row in group["rows"]:
            out[(group["case"], group["dtype"], row["batch"])] = tuple(row["outputs"])
    return out


def short(commit):
    head, plus, rest = commit.partition("+")
    return head[:7] + plus + rest


def agreement(files, arm):
    docs = {name: load(HERE / sub) for name, sub in files}
    for name, doc in docs.items():
        env = doc["env"]
        print(f"  {name}: {env['gpu']} (cc {env['capability']}, {env['sm_count']} SMs), "
              f"torch {env['torch']}, Triton {env['triton']}, commit {short(env['git']['commit'])}")
    tables = {name: hashes(doc, arm) for name, doc in docs.items()}
    keys = set.intersection(*(set(t) for t in tables.values()))
    groups = {}
    for key in keys:
        case, dtype, _ = key
        same = len({tables[name][key] for name in tables}) == 1
        cell = groups.setdefault((case, "float32" if dtype == "float32" else "half and TF32"), [0, 0])
        cell[0] += same
        cell[1] += 1
    for (case, kind), (eq, tot) in sorted(groups.items()):
        print(f"  {case:20s} {kind:14s} {eq} of {tot} equal on every GPU")
    for kind in ("float32", "half and TF32"):
        eq = sum(v[0] for (c, k), v in groups.items() if k == kind)
        tot = sum(v[1] for (c, k), v in groups.items() if k == kind)
        print(f"  all cases {kind}: {eq} of {tot}")


print("portable_tc, arm truestar_portable:")
agreement([(g, f"portable_tc/fp_{g}.json") for g in ("A10G", "L4", "H100")], "truestar_portable")
print("portable_tc, arm truestar_det (plain tensor cores):")
agreement([(g, f"portable_tc/fp_{g}.json") for g in ("A10G", "L4", "H100")], "truestar_det")
print("xchip, arm truestar_det:")
agreement([(g, f"xchip/fp_det_{g}.json") for g in ("rtx5060_laptop", "A10", "L4", "L40S", "H100")],
          "truestar_det")

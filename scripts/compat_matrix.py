"""The dependency version matrix for .github/workflows/compat-matrix.yml.

Every factor has a few abstract levels (oldest, newest, ...). A level resolves to a concrete version
per Python, because the newest numpy, onnxruntime and transformers drop old Pythons. Rows that pip
cannot install (no wheel, or a declared bound that excludes the combination) are removed, then rows
are picked greedily until every pair of levels that some installable row holds appears in a chosen
row (a pairwise covering design). The bounds below were read from PyPI metadata (requires_python,
requires_dist and the wheel tags) on 2026-11-24.

    python scripts/compat_matrix.py            the Linux rows as a markdown table
    python scripts/compat_matrix.py --github   matrix=<json> for $GITHUB_OUTPUT (all OSes)
    python scripts/compat_matrix.py --check    verify that every pair is covered, exit 1 if not
    python scripts/compat_matrix.py --verify ROW_JSON   compare installed versions with a row
"""
import itertools
import json
import sys

PYTHONS = ["3.10", "3.11", "3.12", "3.13"]
TORCH = ["2.8.0", "2.11.0", "2.15.0"]          # 2.8: the oldest that passes (probes below)
TRANSFORMERS = ["4.48.3", "4.57.6", "5.0.0", "5.24.1"]
FACTORS = {
    "python": PYTHONS,
    "torch": TORCH,
    "numpy": ["oldest", "newest"],
    "transformers": TRANSFORMERS,
    "numba": ["oldest", "newest"],
    "onnx": ["year-old", "newest"],
    "mcp": ["1.10.1", "1.30.0"],               # the declared floor and the newest 1.x
}

# numpy 2.3 and onnxruntime 1.24 dropped 3.10 wheels, numpy 2.5 dropped 3.11
NUMPY_NEWEST = {"3.10": "2.2.6", "3.11": "2.4.6", "3.12": "2.5.5", "3.13": "2.5.5"}
# the oldest numba whose declared numpy bound admits this numpy (pyproject floor: 0.60)
NUMBA_OLDEST = {"1.26.4": "0.60.0", "2.2.6": "0.61.2", "2.4.6": "0.64.0", "2.5.5": "0.67.0"}
NUMBA_NEWEST = "0.68.1"
ONNX = {"year-old": ("1.19.1", "1.23.2"), "newest": ("1.23.2", "1.32.0")}  # (onnx, onnxruntime)


def installable(r):
    py = r["python"]
    if py == "3.10" and (r["torch"] == "2.15.0"            # torch 2.15 requires Python >= 3.11
                         or r["transformers"] == "5.24.1"  # transformers 5.21+ requires >= 3.11
                         or r["onnx"] == "newest"):        # onnxruntime 1.24+ has no cp310 wheel
        return False
    if py == "3.13" and r["numpy"] == "oldest":            # numpy 1.26 has no cp313 wheel
        return False
    return True


def resolve(r, os_name="ubuntu-latest", probe=False):
    """Concrete pins for an abstract row."""
    numpy = "1.26.4" if r["numpy"] == "oldest" else NUMPY_NEWEST[r["python"]]
    onnx, ort = ONNX[r["onnx"]]
    pins = {"python": r["python"], "torch": r["torch"], "numpy": numpy,
            "transformers": r["transformers"],
            "numba": NUMBA_OLDEST[numpy] if r["numba"] == "oldest" else NUMBA_NEWEST,
            "onnx": onnx, "onnxruntime": ort, "mcp": r["mcp"]}
    short = {"oldest": "old", "newest": "new", "year-old": "old"}
    name = (f"{os_name.split('-')[0]} py{r['python']} torch{r['torch']} np{numpy} tf{r['transformers']}"
            f" numba{pins['numba']} ort{ort} mcp{r['mcp']}" + (" (torch floor probe)" if probe else ""))
    return {"os": os_name, "name": name, "probe": probe,
            "levels": {k: short.get(v, v) for k, v in r.items()}, **pins}


def all_rows():
    keys = list(FACTORS)
    for combo in itertools.product(*FACTORS.values()):
        r = dict(zip(keys, combo))
        if installable(r):
            yield r


def pairs(r):
    keys = list(FACTORS)
    return {((a, r[a]), (b, r[b])) for a, b in itertools.combinations(keys, 2)}


def covering():
    rows = list(all_rows())
    todo = set().union(*(pairs(r) for r in rows))
    chosen = []
    # always keep the oldest and the newest installable row, then fill greedily
    oldest = {"python": "3.10", "torch": TORCH[0], "numpy": "oldest", "transformers": TRANSFORMERS[0],
              "numba": "oldest", "onnx": "year-old", "mcp": "1.10.1"}
    newest = {"python": "3.13", "torch": TORCH[-1], "numpy": "newest", "transformers": TRANSFORMERS[-1],
              "numba": "newest", "onnx": "newest", "mcp": "1.30.0"}
    for r in (oldest, newest):
        assert installable(r)
        chosen.append(r)
        todo -= pairs(r)
    while todo:
        best = max(rows, key=lambda r: len(pairs(r) & todo))  # first maximum: deterministic
        chosen.append(best)
        todo -= pairs(best)
    return chosen, oldest, newest


def matrix():
    chosen, oldest, newest = covering()
    include = [resolve(r) for r in chosen]
    # torch below the oldest level is known not to work (docs/COMPATIBILITY.md) and pyproject
    # declares torch>=2.8: probe 2.1 and 2.5 on the oldest row and 2.7 on the newest Python 3.12 row
    # (the workflow installs the wheel there without its requirements), so a change in that answer
    # shows up; probe jobs may fail without failing the run
    include.append(resolve(dict(oldest, torch="2.1.2"), probe=True))
    include.append(resolve(dict(oldest, torch="2.5.1"), probe=True))
    include.append(resolve(dict(newest, python="3.12", torch="2.7.1"), probe=True))
    for os_name in ("windows-latest", "macos-latest"):
        include += [resolve(oldest, os_name), resolve(newest, os_name)]
    return include


def check():
    chosen, _, _ = covering()
    every = set().union(*(pairs(r) for r in all_rows()))
    got = set().union(*(pairs(r) for r in chosen))
    missing = every - got
    print(f"{len(chosen)} Linux rows cover {len(got)} of {len(every)} installable pairs")
    for m in sorted(missing):
        print("  missing", m)
    return 1 if missing else 0


def verify(row):
    from importlib.metadata import version
    bad = []
    for pkg in ("torch", "numpy", "transformers", "numba", "onnx", "onnxruntime", "mcp"):
        got = version(pkg).split("+")[0]
        print(f"{pkg:14s} want {row[pkg]:10s} got {version(pkg)}")
        if got != row[pkg]:
            bad.append(pkg)
    want_py = row["python"]
    have_py = f"{sys.version_info[0]}.{sys.version_info[1]}"
    print(f"{'python':14s} want {want_py:10s} got {sys.version.split()[0]}")
    if have_py != want_py:
        bad.append("python")
    if bad:
        print("installed versions differ from the matrix row:", ", ".join(bad))
        return 1
    return 0


def main(argv):
    if argv[:1] == ["--github"]:
        print("matrix=" + json.dumps({"include": matrix()}, separators=(",", ":")))
        return 0
    if argv[:1] == ["--check"]:
        return check()
    if argv[:1] == ["--verify"]:
        return verify(json.loads(argv[1]))
    cols = ["os", "python", "torch", "numpy", "transformers", "numba", "onnx", "onnxruntime", "mcp"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in matrix():
        print("| " + " | ".join(r[c].replace("-latest", "") + (" (probe)" if c == "torch" and r["probe"] else "")
                                 for c in cols) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

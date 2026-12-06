"""Fill the release placeholders ({{NAME}}) in README.md, CHANGELOG.md and the release notes from the
final ranking of the official bench pass.

The README "Measured" table has one row per official group (S1 to S8, A1, A2, A8). Their numbers come
from one input, so the three texts never disagree:

* a JSON file (``--ranking ranking.json``), the format below, or
* a ranking written as markdown in the style of RANKING_0.3.0_FINAL.md (``--ranking-md file.md``),
  whose ``| S1 | ...`` rows carry ``NW/NT/NL`` and optionally ``A.AAx to B.BBx`` and ``geomean C.CCx``,
  plus ``--pass pass.json`` for the pass block (the markdown has no machine readable pass header).

JSON format::

    {
      "pass": {"date": "2026-12-05", "gpu": "one NVIDIA L40S", "clock_mhz": 1500, "os": "Linux",
               "torch": "2.11.0", "triton": "3.6.0", "cuda": "12.8", "driver": "570.00",
               "commit": "abcdef12", "results_label": "2026-12-05_abcdef12"},
      "groups": {"S1": {"quotable": true, "win": 2, "tie": 4, "loss": 2,
                        "min": 0.80, "max": 1.40, "geomean": 1.02}, ...,
                 "S7": {"quotable": false, "reason": "no QUOTABLE file"}},
      "fa2": {"win": 0, "tie": 5, "loss": 75},
      "refusals": ["S8: 1 mixtral float32 row failed to compile (torch.compile timeout)"],
      "a2_refusals_scored_loss": true
    }

Every group of GROUPS must be listed (quotable or not). The script refuses, and writes nothing, when a
placeholder would stay unfilled, a quotable group has no rows, a ratio range is out of order, FA2 shows a
win (the README says it has none), or A2 is quotable without its TS420 refusals scored as losses. It
never writes a total score: the score is internal.

usage:
    python tools/fill_release_numbers.py --ranking ranking.json [--release-date 2026-12-05]
        [--notes path/to/RELEASE_NOTES.md] [--root .] [--check]
    python tools/fill_release_numbers.py --check            # list placeholders left, exit 1 if any
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import re
import sys

GROUPS = {
    "S1": "LLM training step",
    "S2": "CNN training, convolution backward and vision inference",
    "S3": "attention forward and backward",
    "S4": "decode attention and decode steps",
    "S5": "GEMM",
    "S6": "small batch launch",
    "S7": "CPU executor",
    "S8": "mixture of experts",
    "A1": "cold compile and warm start",
    "A2": "peak memory",
    "A8": "data loader",
}
PASS_KEYS = ("date", "gpu", "clock_mhz", "os", "torch", "triton", "cuda", "driver", "commit", "results_label")
TOKEN_RE = re.compile(r"\{\{([A-Z0-9_]+)\}\}")
LABEL_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9a-f]{7,40}$")
DEFAULT_FILES = ("README.md", "CHANGELOG.md")


class FillError(ValueError):
    pass


def _x(v: float) -> str:
    return f"{v:.2f}x"


def _num(g: dict, k: str):
    v = g.get(k)
    if v is None:
        return None
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v <= 0:
        raise FillError(f"{k}={v!r} is not a positive finite ratio")
    return float(v)


def validate(data: dict) -> None:
    p = data.get("pass")
    if not isinstance(p, dict):
        raise FillError("missing 'pass' block")
    missing = [k for k in PASS_KEYS if p.get(k) in (None, "")]
    if missing:
        raise FillError(f"pass block lacks {missing}")
    if not re.fullmatch(r"[0-9a-f]{7,40}", str(p["commit"])):
        raise FillError(f"commit {p['commit']!r} is not a hex sha")
    if not LABEL_RE.match(str(p["results_label"])):
        raise FillError(f"results_label {p['results_label']!r} is not YYYY-MM-DD_<sha>")
    if not str(p["results_label"]).startswith(str(p["date"]) + "_"):
        raise FillError("results_label does not start with the pass date")
    groups = data.get("groups")
    if not isinstance(groups, dict):
        raise FillError("missing 'groups'")
    absent = [k for k in GROUPS if k not in groups]
    if absent:
        raise FillError(f"groups missing (list them, with quotable false if not measured): {absent}")
    extra = [k for k in groups if k not in GROUPS]
    if extra:
        raise FillError(f"unknown groups {extra}")
    for k, g in groups.items():
        if not g.get("quotable"):
            continue
        counts = [g.get(c) for c in ("win", "tie", "loss")]
        if any(not isinstance(c, int) or isinstance(c, bool) or c < 0 for c in counts):
            raise FillError(f"{k}: win, tie and loss must be counts")
        if sum(counts) == 0:
            raise FillError(f"{k}: quotable with no rows")
        lo, hi, gm = _num(g, "min"), _num(g, "max"), _num(g, "geomean")
        if lo is not None and hi is not None and lo > hi:
            raise FillError(f"{k}: min {lo} above max {hi}")
        if gm is not None and lo is not None and hi is not None and not (lo <= gm <= hi):
            raise FillError(f"{k}: geomean {gm} outside {lo} to {hi}")
    if groups["A2"].get("quotable") and data.get("a2_refusals_scored_loss") is not True:
        raise FillError("A2 is quotable only with its TS420 refusals scored as losses "
                        "(set a2_refusals_scored_loss true after checking the memory verdicts)")
    fa2 = data.get("fa2")
    if not isinstance(fa2, dict) or any(not isinstance(fa2.get(c), int) for c in ("win", "tie", "loss")):
        raise FillError("missing 'fa2' counts (win, tie, loss) against FlashAttention 2")
    if fa2["win"] != 0:
        raise FillError("FA2 shows a win: the README says Truestar wins no row against FlashAttention 2; "
                        "rewrite that sentence before filling")
    if not isinstance(data.get("refusals"), list):
        raise FillError("'refusals' must be a list (empty when no row was refused or failed)")


def _wtl(g: dict) -> str:
    if not g.get("quotable"):
        return "not measured in this pass (no QUOTABLE file)"
    n = g["win"] + g["tie"] + g["loss"]
    return f"{g['win']} / {g['tie']} / {g['loss']} of {n} rows"


def _range(g: dict) -> str:
    if not g.get("quotable"):
        reason = str(g.get("reason") or "")
        return "" if reason in ("", "no QUOTABLE file") else reason
    lo, hi, gm = g.get("min"), g.get("max"), g.get("geomean")
    if lo is not None and hi is not None:
        s = _x(lo) if lo == hi else f"{_x(lo)} to {_x(hi)}"
        return s + (f" (geomean {_x(gm)})" if gm is not None else "")
    if gm is not None:
        return f"geomean {_x(gm)}"
    return "per row in INDEX.md"


def values(data: dict, release_date: str) -> dict:
    """Every placeholder's text, from validated data."""
    validate(data)
    p, groups = data["pass"], data["groups"]
    v = {
        "PASS_DATE": str(p["date"]), "GPU": str(p["gpu"]), "CLOCK_MHZ": str(p["clock_mhz"]),
        "OS": str(p["os"]), "TORCH": str(p["torch"]), "TRITON": str(p["triton"]), "CUDA": str(p["cuda"]),
        "DRIVER": str(p["driver"]), "COMMIT": str(p["commit"])[:8], "RESULTS_LABEL": str(p["results_label"]),
        "RELEASE_DATE": release_date,
    }
    fa2 = data["fa2"]
    v["FA2_WTL"] = f"{fa2['win']} / {fa2['tie']} / {fa2['loss']}"
    tw = tt = tl = 0
    for k, g in groups.items():
        v[f"{k}_WTL"] = _wtl(g)
        v[f"{k}_RANGE"] = _range(g)
        if g.get("quotable"):
            tw, tt, tl = tw + g["win"], tt + g["tie"], tl + g["loss"]
    v["TOTAL_WTL"] = f"{tw} / {tt} / {tl} of {tw + tt + tl} rows"
    weak = [(g["loss"] / (g["win"] + g["tie"] + g["loss"]), k) for k, g in groups.items()
            if g.get("quotable") and g["loss"] > g["win"]]
    weak.sort(key=lambda t: (-t[0], t[1]))
    v["WEAKEST_GROUPS"] = ("; ".join(
        f"{k} {GROUPS[k]} ({groups[k]['win']} of {groups[k]['win'] + groups[k]['tie'] + groups[k]['loss']} rows win)"
        for _, k in weak) or "no group has more losses than wins")
    issues = []
    for k, g in groups.items():
        if not g.get("quotable"):
            issues.append(f"- {k} {GROUPS[k]}: not measured in the official pass ({g.get('reason') or 'no QUOTABLE file'}).")
        elif g["loss"]:
            n = g["win"] + g["tie"] + g["loss"]
            low = f", down to {_x(g['min'])}" if g.get("min") is not None and g["min"] < 0.95 else ""
            issues.append(f"- {k} {GROUPS[k]}: {g['loss']} of {n} rows lose to the best baseline{low}.")
    v["KNOWN_ISSUES_SPEED"] = "\n".join(issues) if issues else "- No group of the official pass has a losing row."
    ref = [str(r).strip() for r in data["refusals"] if str(r).strip()]
    v["REFUSALS"] = ("Refused or failed rows of this pass, counted with the wins and losses above: "
                     + "; ".join(ref) + ".") if ref else "No row of this pass was refused or failed to compile."
    return v


def fill_text(text: str, vals: dict) -> str:
    def sub(m):
        k = m.group(1)
        if k not in vals:
            raise FillError(f"no value for placeholder {{{{{k}}}}}")
        return vals[k]
    out = TOKEN_RE.sub(sub, text)
    left = TOKEN_RE.findall(out)
    if left:
        raise FillError(f"placeholders left after filling: {sorted(set(left))}")
    return out


def _read(path: str) -> tuple[str, bool]:
    raw = open(path, "rb").read().decode("utf-8")
    return raw.replace("\r\n", "\n"), "\r\n" in raw


def fill_files(paths, vals: dict) -> dict:
    """Fill every file in memory first; write only when all of them fill (all or nothing)."""
    done = {}
    for p in paths:
        text, crlf = _read(p)
        out = fill_text(text, vals)
        done[p] = out.replace("\n", "\r\n") if crlf else out
    for p, out in done.items():
        with open(p, "wb") as f:
            f.write(out.encode("utf-8"))
    return done


def remaining(paths) -> dict:
    return {p: sorted(set(TOKEN_RE.findall(_read(p)[0]))) for p in paths}


_WTL_RE = re.compile(r"(\d+)\s*W\s*[/ ]\s*(\d+)\s*T\s*[/ ]\s*(\d+)\s*L")
_RANGE_RE = re.compile(r"(\d+(?:\.\d+)?)x to (\d+(?:\.\d+)?)x")
_GM_RE = re.compile(r"geomean (\d+(?:\.\d+)?)x")


def parse_ranking_md(text: str) -> dict:
    """Group rows of a RANKING_0.3.0_FINAL style markdown: the last NW/NT/NL on a group's row is its
    verdict; EXCLUDED (or no verdict) means not quotable. The first row per group wins."""
    groups = {}
    for line in text.splitlines():
        m = re.match(r"\|\s*(S[1-8]|A[0-9]{1,2})\s*\|", line)
        if not m or m.group(1) not in GROUPS or m.group(1) in groups:
            continue
        k = m.group(1)
        wtl = _WTL_RE.findall(line)
        if "EXCLUDED" in line or not wtl:
            groups[k] = {"quotable": False, "reason": "no QUOTABLE file"}
            continue
        w, t, l = (int(x) for x in wtl[-1])
        g = {"quotable": True, "win": w, "tie": t, "loss": l}
        rng = _RANGE_RE.findall(line)
        if rng:
            g["min"] = min(float(a) for a, _ in rng)
            g["max"] = max(float(b) for _, b in rng)
        gm = _GM_RE.findall(line)
        if gm:
            g["geomean"] = float(gm[-1])
            if "min" in g and not (g["min"] <= g["geomean"] <= g["max"]):
                del g["geomean"]
        groups[k] = g
    return groups


def load(args) -> dict:
    if args.ranking:
        with open(args.ranking, encoding="utf-8") as f:
            return json.load(f)
    if not args.pass_json:
        raise FillError("--ranking-md needs --pass with the pass block (and fa2, refusals)")
    with open(args.pass_json, encoding="utf-8") as f:
        data = json.load(f)
    with open(args.ranking_md, encoding="utf-8") as f:
        parsed = parse_ranking_md(f.read())
    data["groups"] = {**parsed, **data.get("groups", {})}
    return data


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--ranking", help="ranking JSON")
    src.add_argument("--ranking-md", help="RANKING_0.3.0_FINAL style markdown")
    ap.add_argument("--pass", dest="pass_json", help="JSON with pass, fa2, refusals (for --ranking-md)")
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--notes", action="append", default=[], help="release notes file(s) to fill too")
    ap.add_argument("--release-date", default=None, help="date for the CHANGELOG heading (default: today)")
    ap.add_argument("--check", action="store_true", help="only list placeholders left; exit 1 if any")
    args = ap.parse_args(argv)
    paths = [os.path.join(args.root, f) for f in DEFAULT_FILES] + list(args.notes)
    if args.check and not (args.ranking or args.ranking_md):
        left = {p: t for p, t in remaining(paths).items() if t}
        for p, t in left.items():
            print(f"{p}: {', '.join(t)}")
        print("placeholders left" if left else "no placeholders left")
        return 1 if left else 0
    try:
        data = load(args)
        vals = values(data, args.release_date or _dt.date.today().isoformat())
        if args.check:
            for p in paths:
                text, _ = _read(p)
                fill_text(text, vals)
            print("all placeholders fill; nothing written (--check)")
            return 0
        fill_files(paths, vals)
    except FillError as e:
        print(f"fill_release_numbers: REFUSED, nothing written: {e}", file=sys.stderr)
        return 2
    for p in paths:
        print(f"filled {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

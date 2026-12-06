"""docs/CLI.md is the command line reference generated from the argparse parser of `truestar`
(scripts/gen_cli_reference.py): every subcommand has a section, every argument has help text, and
the committed page is what the script writes from the parser today."""

import importlib.util
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _gen():
    spec = importlib.util.spec_from_file_location("gen_cli_reference",
                                                  os.path.join(ROOT, "scripts", "gen_cli_reference.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_cli_page_is_current():
    assert _gen().problems() == [], "run: PYTHONPATH=src python scripts/gen_cli_reference.py"


def test_every_argument_has_help_text():
    assert _gen().undocumented() == []


def test_every_subcommand_and_flag_is_on_the_page():
    g = _gen()
    text = g.render()
    cmds = g.commands()
    assert len(cmds) >= 40
    names = [c[0] for c in cmds]
    for top in ("truestar check", "truestar export", "truestar splice", "truestar bits record", "truestar serve"):
        assert top in names
    for full, p, _ in cmds:
        assert f"\n## {full}\n" in text, full
        section = text.split(f"\n## {full}\n", 1)[1].split("\n## ", 1)[0]
        for a in p._actions:
            for opt in a.option_strings:
                if opt.startswith("--") and opt != "--help":
                    assert f"`{opt}" in section or f", {opt}" in section, (full, opt)


def test_a_flag_added_to_the_parser_makes_the_page_stale(monkeypatch, tmp_path):
    g = _gen()
    out = tmp_path / "CLI.md"
    out.write_text(g.render(), encoding="utf-8")
    assert g.problems(str(out)) == []
    build = g._parser

    def with_extra():
        p = build()
        sub = g._subactions(p)[0]
        sub.choices["check"].add_argument("--brand-new-flag", help="a flag the page does not know")
        return p

    monkeypatch.setattr(g, "_parser", with_extra)
    assert g.problems(str(out)) == [f"stale page {os.path.relpath(str(out), g.ROOT)}"]
    assert "--brand-new-flag" in g.render()


def test_an_option_without_help_is_reported(monkeypatch):
    g = _gen()
    build = g._parser

    def bare():
        p = build()
        g._subactions(p)[0].choices["codes"].add_argument("--bare")
        return p

    monkeypatch.setattr(g, "_parser", bare)
    assert ("truestar codes", "--bare") in g.undocumented()


def test_the_page_holds_no_machine_paths():
    text = _gen().render()
    for marker in ("site-packages", "\\Users\\", "/home/", "/srv/", "/tmp/", " at 0x"):
        assert marker not in text, marker
    assert re.search(r"^usage: truestar check ", text, re.M)

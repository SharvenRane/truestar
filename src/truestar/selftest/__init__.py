"""Install time self test: ``truestar selftest``.

    truestar selftest                         run the CPU cases, print a verdict, exit 0 or 1
    truestar selftest --record st.json        also write a sealed record of this run
    truestar selftest --against old.json      compare with an earlier record (after a driver, toolkit,
                                              torch or Truestar change)
    truestar selftest --device cuda           the GPU cases (hashes recorded on an NVIDIA A10G)

Python:

    from truestar.selftest import run
    doc = run()                  # the record as a dict; doc["verdict"] is "pass" or "fail"

Each case (``truestar.selftest.cases``) compiles a small native program with the compiled executor,
runs it on inputs built from integers, and checks two things: the result is within its bound of the
float64 reference interpreter, and the SHA256 of its bits equals the hash shipped with this version
(``expected.json``) for ``exact`` cases. Codes: TS2100 to TS2105 (docs/ERRORS.md). Scope: the hashes
are those of this Truestar version; a record from another version is compared case by case and
every difference is listed, never waived. Docs: docs/SELFTEST.md.
"""

from .run import EXPECTED_PATH, SCHEMA, compare_records, load_expected, run, to_text, verify_record

__all__ = ["run", "to_text", "compare_records", "verify_record", "load_expected", "SCHEMA", "EXPECTED_PATH"]

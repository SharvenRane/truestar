"""One command outsider check: ``truestar witness``.

    truestar witness                          run the published corpus and the selftest cases on this
                                              CPU, tamper one output by one ulp, print PASS, FAIL or OWED
    truestar witness --record w.json          also write the sealed record of this run
    truestar witness --compare a.json b.json  compare records from several machines bit for bit

Python:

    from truestar.witness import run
    doc = run()                  # the record as a dict; doc["verdict"] is "pass" or "fail"

Each corpus case (``corpus.json``, shipped in the wheel and published in the repo) carries its
inputs, the float64 reference and the bits Truestar's compiled executor gave when the version was
recorded. A case is ``same`` when this machine gives the recorded bits within the bound,
``within`` when a bounded case has other bits inside the bound, ``owed`` when nothing was recorded
for this device (checked against float64 only), and ``fail`` otherwise. The tamper probe moves one
output element of a passing exact case by one ulp and requires the check to refuse it. Codes:
TS2520 to TS2528 (docs/ERRORS.md). Docs: docs/WITNESS.md.
"""

from .corpus import CORPUS_PATH, generate, load_corpus
from .run import SCHEMA, compare, compare_text, run, tamper_probe, to_text, verify_record

__all__ = ["run", "compare", "compare_text", "to_text", "verify_record", "tamper_probe", "load_corpus",
           "generate", "SCHEMA", "CORPUS_PATH"]

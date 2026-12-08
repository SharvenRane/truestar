"""Attestations of Truestar evidence and sampled training challenges (docs/ATTEST.md).

    from truestar import attest
    env = attest.wrap("after.json", key)             # changepack manifest, evalcert certificate or challenge report
    attest.save(env, "after.dsse.json")
    st = attest.verify("after.dsse.json", public_key)  # the in-toto statement, or AttestError with a TS code

Command line: ``truestar attest keygen|wrap|verify|select`` (``--format agent`` for JSON). Trust weighted
sampling per (device class, kernel, shape), opt in: :mod:`truestar.attest.trust`.
Importing this package loads neither torch nor ``cryptography``.
"""

from .challenge import (CHALLENGE_SCHEMA, ChallengeError, bad_steps, check_report, journal_head, miss_exact,
                        miss_with_replacement, miss_without_replacement, select, steps_needed)
from .trust import (LEDGER_SCHEMA, TrustLedger, check_trust_report, miss_trust, parse_beacon, select_trust,
                    shape_bucket, trust_key, trust_report_doc)
from .envelope import (PAYLOAD_TYPE, PREDICATE_TYPES, STATEMENT_TYPE, AttestError, file_sha256, keyid, kind_of,
                       load, open_envelope, pae, save, sign_payload, to_bundle, verify, wrap)

__all__ = ["CHALLENGE_SCHEMA", "ChallengeError", "bad_steps", "check_report", "journal_head", "miss_exact",
           "miss_with_replacement", "miss_without_replacement", "select", "steps_needed",
           "PAYLOAD_TYPE", "PREDICATE_TYPES", "STATEMENT_TYPE", "AttestError", "file_sha256", "keyid", "kind_of",
           "load", "open_envelope", "pae", "save", "sign_payload", "to_bundle", "verify", "wrap",
           "LEDGER_SCHEMA", "TrustLedger", "check_trust_report", "miss_trust", "parse_beacon", "select_trust",
           "shape_bucket", "trust_key", "trust_report_doc"]

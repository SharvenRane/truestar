"""Machine checked error certificates for the bound constants the verifier relies on (docs/CERTIFICATES.md).

    from truestar.certs import check_dir
    results = check_dir()        # every certificate under proofs/certs, each checked against the code

A certificate is a JSON proof (``proofs/certs/*.json``) that a bound holds under a stated rounding model,
written as steps of elementary lemmas; ``checker`` verifies every step with exact rational arithmetic on
the certificate's parameter grid and compares the proven bound with the one the code uses
(``links``). ``truestar certs check`` runs it; tests/test_certs.py runs it in the CPU suite.
"""

from .checker import RULES, SCHEMA, SCHEMA_VERSION, Result, check, check_dir, default_dir, load
from .forms import CertError, Form

__all__ = ["RULES", "SCHEMA", "SCHEMA_VERSION", "CertError", "Form", "Result", "check", "check_dir", "default_dir",
           "load"]

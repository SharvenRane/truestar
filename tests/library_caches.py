"""The files numba keeps of the library's own compiled functions, so a timed child process can be told
apart from the one time compile of the library.

Every ``cache=True`` numba function of the library is compiled once per checkout or install and kept on
disk: in the ``__pycache__`` folders under ``src/truestar``, or under NUMBA_CACHE_DIR when it is set. In
a fresh checkout they are empty and the first process that calls such a function compiles it. The
shared CPU test box clones every request fresh, so whichever process of a suite called a function
first paid for it: ``cookbook/catch_lying_runtime.py`` took 93 s in a fresh clone and 10 s in the same
clone once those files existed (both with an empty kernel cache, 2026-12-07, docs/FLAKY_TESTS.md). A
wall time budget of an example is for the example, so ``tests/test_examples.py`` and
``tests/test_cookbook.py`` time a child again, with a new empty kernel cache, when the first run wrote
any of these files, and judge the second run.
"""

import os

SUFFIXES = (".nbi", ".nbc")


def library_caches(src):
    """The set of numba cache files of the library under ``src`` (the folder holding ``truestar``) and
    under NUMBA_CACHE_DIR when it is set."""
    roots = [os.path.join(src, "truestar")]
    if os.environ.get("NUMBA_CACHE_DIR"):
        roots.append(os.environ["NUMBA_CACHE_DIR"])
    found = set()
    for root in roots:
        for d, _, files in os.walk(root):
            found.update(os.path.join(d, f) for f in files if f.endswith(SUFFIXES))
    return found

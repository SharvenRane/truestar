"""pytest with a given transformers first on sys.path (the box keeps it in its own directory).

    bash tools/ovh_script.sh <ref> scripts/pytest_with_transformers.py 5.24.0 tests/test_hf_models.py -k qwen

The transformers directory is the one scripts/hf_top_coverage.py --tf installs (TRUESTAR_PYDEPS,
default /srv/truestar/pydeps/transformers-<version>); it is installed on first use.
"""
import os
import subprocess
import sys

ver, args = sys.argv[1], sys.argv[2:]
target = os.path.join(os.environ.get("TRUESTAR_PYDEPS", "/srv/truestar/pydeps"), f"transformers-{ver}")
if not os.path.isdir(os.path.join(target, "transformers")):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", target, f"transformers=={ver}"],
                   check=True)
sys.path.insert(0, target)
os.environ["PYTHONPATH"] = target + os.pathsep + os.environ.get("PYTHONPATH", "")
import pytest  # noqa: E402

raise SystemExit(pytest.main(args))

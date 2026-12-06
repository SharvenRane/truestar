# Published benchmark rows

One folder per bench pass, named <date>_<commit>, written by `scripts/benchspec.py --publish`:
the raw JSON each script wrote, and INDEX.md / INDEX.json with each file's verdict (QUOTABLE or
PROVISIONAL, with the reasons) and the baselines it did not run. The spec is
[docs/BENCHMARKING.md](../../docs/BENCHMARKING.md). No pass under spec version 1 has been published
yet (2026-11-30): the first is the integrator's locked pass of Truestar 0.3.

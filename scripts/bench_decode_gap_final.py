"""The 2026-11-27 decode gap measurement in one container: attention bfloat16 (batch 1 and 8,
contexts 1024 to 16384), attention float16 (contexts 2048 and 16384), and the decode block
bfloat16 (contexts 2048, 8192, 16384); 10 rounds x 2 samples = 20 samples per tool.

    PYTHONPATH=src python scripts/bench_decode_gap_final.py
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
COMMON = ["--rounds", "10", "--samples", "2", "--warm", "0.3"]
RUNS = [["--what", "attn", "--dtypes", "bfloat16"],
        ["--what", "attn", "--dtypes", "float16", "--contexts", "2048,16384"],
        ["--what", "block", "--dtypes", "bfloat16", "--contexts", "2048,8192,16384"]]

for r in RUNS:
    subprocess.run([sys.executable, os.path.join(HERE, "bench_decode_gap.py")] + r + COMMON, check=False)

# Raw rows of the edge tool pages

Every file here was written by the command named in the page that quotes it, on 2026-11-30.
Paths inside the files are relative to the repository; the GPU and the commit are listed here.

| file | machine | commit | page |
|---|---|---|---|
| verify_demo_rtx5060.json | G14, RTX 5060 Laptop, torch 2.11.0+cu128 | e8291c71 | VERIFY.md |
| verify_demo_radeon780m.json | G14, Radeon 780M, torch 2.15.0+rocm10.2.0 | e8291c71 | VERIFY.md |
| verify_rowsum_triton_rtx5060.json, verify_rowsum_triton_nomask_rtx5060.json | G14, RTX 5060 Laptop | e8291c71 | VERIFY.md |
| verify_rowsum_triton_radeon780m.json, verify_rowsum_triton_nomask_radeon780m.json | G14, Radeon 780M | e8291c71 | VERIFY.md |
| verify_compile_{relu,cumsum,hinge,rowsum}_rtx5070ti.json | PC, RTX 5070 Ti, torch 2.11.0+cu128 | bb01efe1 | VERIFY.md |
| migrate_rtx5060_to_radeon780m_{float32,float16,bfloat16}.json | recorded on the RTX 5060, compared on the Radeon 780M | b93f9ea6 | MIGRATE_CHECK.md |
| evalcert_rtx5060.json, evalcert_eager_rtx5060.json | G14, RTX 5060 Laptop | b654c13d | EVAL_CERT.md |
| evalcert_eager_radeon780m.json, evalcert_check_radeon780m.json | G14, Radeon 780M | b654c13d | EVAL_CERT.md |
| bits_check_truestar_rtx5060_on_radeon780m.json, bits_check_eager_rtx5060_on_radeon780m.json, firstdiff_eager_rtx5060_vs_radeon780m.json | recorded on the RTX 5060, checked on the Radeon 780M | 49596184 | BISECT.md |

The verify files from b654c13d and 16dd80c1 were replaced by the e8291c71 rerun (examples rewritten,
generic protocol ids, the same verdicts). The migrate files predate the cannot_judge status; every
changed module in them was a leaf judged benign, so their status is the same under the current code.

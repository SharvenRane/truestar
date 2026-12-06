# Truestar stream D, EXL2 tensors and their dequantized weights from exllamav2 itself.
# Converts a tiny random Llama with exllamav2's own convert.py, then reads every linear's dequantized
# float16 weight through exllamav2's loader (get_weight_tensor_dq). Outputs to /kaggle/working/out.
import json, os, subprocess, sys, glob, shutil

W = "/kaggle/working"
OUT = f"{W}/out"
os.makedirs(OUT, exist_ok=True)
log = open(f"{OUT}/log.txt", "w")


def run(cmd, **kw):
    log.write("$ " + " ".join(cmd) + "\n"); log.flush()
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    log.write(r.stdout[-6000:] + "\n" + r.stderr[-6000:] + "\n"); log.flush()
    return r


run([sys.executable, "-m", "pip", "install", "-q", "exllamav2"])
src = f"{W}/exllamav2_src"
run(["git", "clone", "-q", "--depth", "1", "https://github.com/turboderp-org/exllamav2", src])

import torch
import transformers
torch.manual_seed(1201)
cfg = transformers.LlamaConfig(vocab_size=1024, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                               num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=512)
m = transformers.LlamaForCausalLM(cfg).half()
mdir = f"{W}/tiny"
m.save_pretrained(mdir, safe_serialization=True)
tok = transformers.AutoTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer") \
    if False else None
# exllamav2 needs a tokenizer: write a minimal one from a public tokenizer.json is not possible offline,
# so the conversion uses its own tokenizer from the clone's test data if present, else a byte level one
import pandas as pd
pd.DataFrame({"text": [" ".join(str(i * 7 % 997) for i in range(j, j + 400)) for j in range(64)]}).to_parquet(f"{W}/cal.parquet")
try:
    from tokenizers import Tokenizer, models, pre_tokenizers
    tk = Tokenizer(models.BPE())
    from tokenizers import trainers
    tr = trainers.BpeTrainer(vocab_size=1024, special_tokens=["<unk>", "<s>", "</s>"])
    tk.pre_tokenizer = pre_tokenizers.ByteLevel()
    tk.train_from_iterator([" ".join(str(i) for i in range(j, j + 50)) for j in range(2000)], tr)
    tk.save(f"{mdir}/tokenizer.json")
    json.dump({"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>",
               "tokenizer_class": "PreTrainedTokenizerFast"}, open(f"{mdir}/tokenizer_config.json", "w"))
except Exception as e:  # noqa: BLE001
    log.write(f"tokenizer: {e!r}\n")

work, outdir = f"{W}/work", f"{W}/exl2"
os.makedirs(work, exist_ok=True)
r = run([sys.executable, f"{src}/convert.py", "-i", mdir, "-o", work, "-cf", outdir, "-b", "3.5",
         "-c", f"{W}/cal.parquet", "-r", "8", "-l", "256", "-mr", "4", "-ml", "256"], cwd=src)
log.write(f"convert rc {r.returncode}\n"); log.flush()

from safetensors.torch import load_file, save_file
st = {}
for f in glob.glob(f"{outdir}/*.safetensors"):
    st.update(load_file(f))
keep = {k: v.contiguous() for k, v in st.items() if any(s in k for s in (".q_", ".bias"))}
sys.path.insert(0, src)
from exllamav2 import ExLlamaV2, ExLlamaV2Config
c = ExLlamaV2Config(outdir)
mod = ExLlamaV2(c)
mod.load()
dq = {}
for mdl in mod.modules:
    for sub in getattr(mdl, "submodules", []) + [mdl]:
        if hasattr(sub, "get_weight_tensor_dq") and getattr(sub, "q_handle", None) is not None:
            dq[f"{sub.key}.producer_dequant"] = sub.get_weight_tensor_dq().detach().cpu().contiguous()
keep.update(dq)
save_file(keep, f"{OUT}/exl2.safetensors", metadata={"producer": "exllamav2 convert.py + get_weight_tensor_dq",
                                                    "torch": torch.__version__})
log.write(f"saved {len(keep)} tensors, {len(dq)} dequantized linears\n")
log.close()

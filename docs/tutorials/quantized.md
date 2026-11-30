# Load and run a quantized checkpoint

A GPTQ checkpoint stores each linear layer as 4 bit codes, a scale and a zero point per group of
inputs. `truestar.models.from_pretrained` keeps exactly those tensors as the model's parameters: no
dequantized copy is made, and what the quantized layer computes is defined by the float64 value of the
codes it holds. This page writes a tiny GPTQ folder, loads it, compares it with the float folder of its
own dequantized weights, and decodes. Every block runs, in order, as one script on a CPU
(`tests/test_tutorials.py`).

For a real model, point `from_pretrained` at a downloaded GPTQ, AWQ or FP8 folder instead of block 2.
A checkpoint that Truestar cannot represent exactly (another bit width, an unsupported group size) is
refused with TS464 and a message that names why, never loaded approximately.

## 1. A small model

```python
import json
import os
import tempfile

import torch
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaForCausalLM

V = 64
torch.manual_seed(0)
hf = LlamaForCausalLM(LlamaConfig(vocab_size=V, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                                  tie_word_embeddings=False)).eval()
state = {k: v.detach().clone() for k, v in hf.state_dict().items()}
```

## 2. Quantize its linear layers and write two folders

`formats.quantize_weight` makes a 4 bit weight with a zero point for each group of 128 inputs
(`int4:g128:zp`). `ckpt.to_gptq` writes it as the four tensors a GPTQ checkpoint holds
(`qweight`, `qzeros`, `scales`, `g_idx`). The second folder holds the same model with every
quantized weight replaced by its exact dequantization in float32: it is what the quantized model is
supposed to compute.

```python
from truestar.quant import ckpt, formats

LINEARS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
quantized, dequantized = dict(state), dict(state)
for i in range(2):
    for lin in LINEARS:
        key = f"model.layers.{i}.{lin}"
        qw = formats.quantize_weight(quantized.pop(key + ".weight"), "int4:g128:zp")
        quantized.update({f"{key}.{name}": t for name, t in ckpt.to_gptq(qw).items()})
        dequantized[key + ".weight"] = qw.dequantize().float()

gptq = {"quant_method": "gptq", "bits": 4, "group_size": 128, "desc_act": False, "sym": False}
folders = {}
for name, tensors, extra in (("gptq", quantized, {"quantization_config": gptq}), ("float", dequantized, {})):
    folders[name] = tempfile.mkdtemp()
    with open(os.path.join(folders[name], "config.json"), "w", encoding="utf-8") as f:
        json.dump({**hf.config.to_dict(), **extra}, f)
    save_file({k: v.contiguous() for k, v in tensors.items()}, os.path.join(folders[name], "model.safetensors"))
sizes = {n: os.path.getsize(os.path.join(p, "model.safetensors")) for n, p in folders.items()}
print("file sizes:", sizes)
```

## 3. Load the quantized folder

The layers named in `LINEARS` load as quantized layers whose leaves are the checkpoint's own codes and
scales. The model compiles for the CPU; the quantized product is computed from the exact float64 value
of the dequantized weight and rounded once.

```python
import truestar
from truestar import models
from truestar.compiler import CompiledExecutor

lm = models.from_pretrained(folders["gptq"], dtype="f32", executor=CompiledExecutor("cpu", "float32"))
leaf = lm.params["l0"]["self_attn"]["q_proj"]
print(f"format {lm.info.quant}; a layer holds {sorted(leaf)}, codes {leaf['qdata'].dtype} {tuple(leaf['qdata'].shape)}")
print(f"parameter bytes: {lm.info.bytes}")
assert lm.info.quant == "int4:g128:zp" and set(leaf) == {"qdata", "qscale", "qzero"}
```

## 4. Compare with the float folder of the same numbers

The format verdict (what int4 costs against the float model) and the kernel verdict (whether the
quantized layers compute what their codes say) are two separate questions
([QUANT.md](../QUANT.md)). The second one is answered here: the quantized model must agree with the
float32 model built from the dequantized weights, up to rounding. The first is printed for
information.

```python
ref = models.from_pretrained(folders["float"], dtype="f32", executor=CompiledExecutor("cpu", "float32"))
ids = torch.randint(0, V, (2, 12), generator=torch.Generator().manual_seed(1))
got, want = lm(ids), ref(ids)
rel = float((got - want).abs().max() / want.abs().max())
with torch.no_grad():
    format_loss = float((want - hf(ids).logits).abs().max() / want.abs().max())
print(f"quantized model against the float model of its dequantized weights: {rel:.1e}")
print(f"what int4 cost against the original float weights (logits, relative): {format_loss:.1e}")
assert rel < 1e-4
```

## 5. Decode

```python
prompt = ids[:, :4]
out = lm.generate(prompt, 6)
assert torch.equal(out, ref.generate(prompt, 6))
print("generated:", out[0].tolist())
```

On a CUDA machine the same load runs the quantized kernel, and the first call of every input shape
checks that kernel against the exact float64 product of the codes it read (TS460 on a mismatch).

## Where next

* Fine tune on a quantized base (QLoRA, `lora.wrap(net, ..., quant="int4:g64")`): [finetune.md](finetune.md)
  and [LORA.md](../LORA.md).
* The formats, the two verdicts and the GPU kernels: [QUANT.md](../QUANT.md).
* The checkpoint families the loader reads: [MODELS.md](../MODELS.md).

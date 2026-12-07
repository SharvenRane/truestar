"""Real small checkpoints from the Hugging Face cache, end to end (coverage 2, 2026-11-28).

The sweeps of docs/MODEL_COVERAGE.md build models from configs with random weights. These are the
published weights of the most downloaded small models (sentence embeddings and rerankers are most
of the Hub's downloads), run on real sentences through their own tokenizer:

    from truestar.testing_real import CHECKPOINTS, load
    model, args = load("minilm")       # None when the checkpoint is not in the local cache

Nothing is downloaded here: ``load`` reads the local cache only (``local_files_only``), so tests
skip on a machine without the files. ``fetch()`` downloads them (a few files each, Apache 2.0 or
MIT licensed) and is never called by a test.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import nn

# name: (repo id, license, head, pooling)
CHECKPOINTS: Dict[str, Tuple[str, str, str, str]] = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "Apache 2.0", "encoder", "mean"),
    "bge_small": ("BAAI/bge-small-en-v1.5", "MIT", "encoder", "cls"),
    "cross_encoder": ("cross-encoder/ms-marco-MiniLM-L6-v2", "Apache 2.0", "classifier", "logits"),
    "mpnet": ("sentence-transformers/all-mpnet-base-v2", "Apache 2.0", "encoder", "mean"),
}
FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.txt",
         "special_tokens_map.json"]

SENTENCES = ["A man is eating food.", "The quick brown fox jumps over the lazy dog near the river bank.",
             "How many people live in Berlin?", "Truestar checks every kernel against float64.",
             "Berlin has a population of 3.5 million registered inhabitants."]
# cross encoder input: (query, passage) pairs, a relevant and an unrelated passage per query
PAIRS = [("How many people live in Berlin?", "Berlin has a population of 3.5 million registered inhabitants."),
         ("How many people live in Berlin?", "A man is eating food."),
         ("What does the fox jump over?", "The quick brown fox jumps over the lazy dog near the river bank."),
         ("What does the fox jump over?", "Truestar checks every kernel against float64."),
         ("Who is eating?", "A man is eating food.")]


class Embed(nn.Module):
    """ids and attention mask [B, T] to L2 normalized sentence embeddings [B, H]: the masked mean of
    the last hidden state (sentence-transformers' mean pooling) or the first token (BGE)."""

    def __init__(self, model: nn.Module, pooling: str):
        super().__init__()
        self.model, self.pooling = model, pooling

    def forward(self, ids, mask):
        """The L2 normalized embedding, CLS or masked mean pooled.

        Args:
            ids: the token ids.
            mask: the attention mask.
        """
        h = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
        if self.pooling == "cls":
            e = h[:, 0]
        else:
            w = mask.to(h.dtype).unsqueeze(-1)
            e = (h * w).sum(1) / w.sum(1).clamp(min=1e-9)
        return (torch.nn.functional.normalize(e, dim=-1),)


class Score(nn.Module):
    """ids, token types and attention mask of (query, passage) pairs to the relevance logits [B, 1]."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, ids, types, mask):
        """The classifier logits.

        Args:
            ids: the token ids.
            types: the token type ids.
            mask: the attention mask.
        """
        return (self.model(input_ids=ids, token_type_ids=types, attention_mask=mask).logits,)


def local_path(name: str) -> Optional[str]:
    """The cached snapshot folder of a checkpoint, or None when it is not on this machine."""
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(CHECKPOINTS[name][0], local_files_only=True, allow_patterns=FILES)
    except Exception:  # noqa: BLE001  (not cached, or no cache at all)
        return None


def fetch(name: str) -> str:
    """Download the checkpoint's files into the Hugging Face cache (network; not used by tests)."""
    from huggingface_hub import snapshot_download
    return snapshot_download(CHECKPOINTS[name][0], allow_patterns=FILES)


def load(name: str, batch: int = 3, offset: int = 0):
    """(wrapped model in eval mode, args) for ``batch`` real inputs starting at ``offset``, padded to
    the longest; None when the checkpoint or its weights file is not cached."""
    import os
    path = local_path(name)
    if path is None or not os.path.exists(os.path.join(path, "model.safetensors")):
        return None
    import transformers
    _, _, head, pooling = CHECKPOINTS[name]
    tok = transformers.AutoTokenizer.from_pretrained(path)
    if head == "classifier":
        pairs = [PAIRS[(offset + i) % len(PAIRS)] for i in range(batch)]
        enc = tok([q for q, _ in pairs], [p for _, p in pairs], padding=True, return_tensors="pt")
        model = transformers.AutoModelForSequenceClassification.from_pretrained(path)
        return Score(model).eval(), (enc["input_ids"], enc["token_type_ids"], enc["attention_mask"])
    text = [SENTENCES[(offset + i) % len(SENTENCES)] for i in range(batch)]
    enc = tok(text, padding=True, return_tensors="pt")
    model = transformers.AutoModel.from_pretrained(path, add_pooling_layer=False) \
        if "bert" in type(transformers.AutoConfig.from_pretrained(path)).__name__.lower() and name != "mpnet" \
        else transformers.AutoModel.from_pretrained(path)
    return Embed(model, pooling).eval(), (enc["input_ids"], enc["attention_mask"])

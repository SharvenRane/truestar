"""The cache keyword of a transformers forward: ``cache`` on 5.25 (``past_key_values`` and
``cache_params`` deprecated, removed in 5.40), ``past_key_values`` or ``cache_params`` before.
truestar.ir.hf_cache and the testing_hf_text wrappers pass the cache by the name the forward takes."""

import warnings
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from truestar.ir import hf_cache


class _Old(nn.Module):
    """A decoder of the releases before 5.25: the cache comes in and out as past_key_values; a
    cache passed by another name lands in **kwargs and is ignored."""

    def forward(self, input_ids, past_key_values=None, use_cache=None, **kwargs):
        self.got = past_key_values
        return SimpleNamespace(logits=input_ids.float(), past_key_values=("new", past_key_values))


class _Mamba(nn.Module):
    def forward(self, input_ids, cache_params=None, use_cache=None, **kwargs):
        return SimpleNamespace(logits=input_ids.float(), cache_params=cache_params)


class _New(nn.Module):
    def forward(self, input_ids, cache=None, use_cache=None, **kwargs):
        return SimpleNamespace(logits=input_ids.float(), cache=cache)


class _Kwargs(nn.Module):
    def forward(self, **kwargs):
        return None


def test_cache_keyword_follows_the_forward_signature():
    assert hf_cache.cache_keyword(_Old()) == "past_key_values"
    assert hf_cache.cache_keyword(_Mamba()) == "cache_params"
    assert hf_cache.cache_keyword(_New()) == "cache"
    assert hf_cache.cache_keyword(_Kwargs()) == "cache"


def test_an_older_forward_gets_the_cache_by_past_key_values():
    m = _Old()
    ids = torch.zeros(1, 2, dtype=torch.long)
    _, got = hf_cache._forward(m, ids, cache="prefix state", past=2)
    assert m.got == "prefix state"          # before: passed as cache=, swallowed by **kwargs
    assert got == ("new", "prefix state")


def test_output_cache_reads_every_name_and_not_the_warning_alias():
    assert hf_cache.output_cache(SimpleNamespace(cache="c")) == "c"
    assert hf_cache.output_cache(SimpleNamespace(past_key_values="p")) == "p"
    assert hf_cache.output_cache(SimpleNamespace(cache_params="s")) == "s"
    assert hf_cache.output_cache(SimpleNamespace()) is None

    class Out:      # 5.25's outputs: past_key_values is a property that warns and returns cache
        cache = None

        @property
        def past_key_values(self):
            raise AssertionError("the deprecated alias was read")

    assert hf_cache.output_cache(Out()) is None


@pytest.mark.parametrize("name", ["bart", "llava"])
def test_text_wrappers_decode_with_no_deprecated_cache_keyword(name):
    """bart (encoder decoder step) and llava (vision language step) on 5.25: before, each decode
    step passed past_key_values= and transformers warned it is removed in 5.40."""
    pytest.importorskip("transformers")
    from truestar import testing_hf_text as T

    if name not in T.available():
        pytest.skip(f"{name} is not in this transformers")
    model, args = T.build(name, batch=2)
    with warnings.catch_warnings(record=True) as caught, torch.no_grad():
        warnings.simplefilter("always")
        out = model(*args)
    assert all(torch.isfinite(o).all() for o in out)
    bad = [str(w.message) for w in caught if "past_key_values" in str(w.message) or "cache_params" in str(w.message)]
    assert not bad, bad

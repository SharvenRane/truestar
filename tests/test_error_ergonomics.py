"""The mistakes a new user makes in the first hour name what was wrong and what to do (docs5, TS023): a step
called without its TrainState, a parameter tree missing a layer, a layer input of the wrong width, a layer
built with a size or dtype it cannot have, export of a plain function, a misspelled public name, a device
name from another framework. Each message carries its code, the sizes involved and the fix line."""

import pytest
import torch

import truestar
from truestar import Tensor, nn, optim
from truestar.codes import CODES

D, H, C, B = 8, 16, 4, 6
net = nn.Sequential(nn.Linear(D, H), nn.GELU(), nn.Linear(H, C))


@truestar.native
def loss(p: net.spec, x: Tensor["B", D], y: Tensor["B", "i64"]) -> Tensor[()]:
    return nn.cross_entropy(net(p, x), y)


def test_ts023_is_registered_with_a_fix():
    from truestar.codes import fix

    assert "TS023" in CODES and "TrainState" in fix("TS023")


def test_a_step_called_with_params_instead_of_its_state_says_so():
    pytest.importorskip("numba")
    step = truestar.train_step(loss, optim.AdamW(lr=1e-2), executor="cpu")
    p = net.init(seed=0)
    x, y = torch.randn(B, D), torch.randint(0, C, (B,))
    with pytest.raises(Exception) as e:
        step(p, x, y)
    text = str(e.value)
    assert "TS023" in text and "step.init(params)" in text and "got dict" in text
    assert "fix (TS023)" in text
    ts = step.init(p)
    ts, r = step(ts, x, y)                                           # the right call still works
    assert float(r.loss) > 0


def test_a_parameter_tree_without_a_layer_names_the_missing_entry():
    p = net.init(seed=0)
    with pytest.raises(KeyError) as e:                               # still a KeyError for old handlers
        net({"0": p["0"]}, torch.randn(B, D))
    text = str(e.value)
    assert isinstance(e.value, nn.core.ParamTreeError)
    assert "'2'" in text and "Sequential" in text and "['0']" in text and "fix (TS023)" in text


def test_a_layer_input_of_the_wrong_width_names_both_sizes():
    p = net.init(seed=0)
    with pytest.raises(Exception) as e:
        net(p, torch.randn(B, D + 2))
    text = str(e.value)
    assert "TS023" in text and "10" in text and "[16, 8]" in text and "8 input features" in text


def test_a_layer_with_an_impossible_size_or_dtype_is_refused_at_construction():
    for args, kw in (((0, 4), {}), ((4, -1), {}), ((2.5, 3), {}), ((2, 4), {"dtype": "float33"})):
        with pytest.raises(ValueError, match="TS023"):
            nn.Linear(*args, **kw)
    assert nn.Linear(2, 4, dtype="bf16").dtype == "bf16"
    assert nn.Linear(3, 5) == nn.Linear(3, 5)                        # still a hashable config


def test_export_of_a_plain_function_says_what_it_takes():
    from truestar.export import ExportError, export

    with pytest.raises(ExportError, match=r"TS023.*torch.nn.Module or a @truestar.native"):
        export(lambda t: t, torch.randn(2, 2), "unused.tsx")


def test_a_misspelled_public_name_offers_the_nearest_ones():
    for mod, bad, good in ((truestar, "trian_step", "train_step"), (nn, "Linaer", "Linear"),
                           (optim, "AdamWW", "AdamW")):
        with pytest.raises(AttributeError, match=f"did you mean.*'{good}'"):
            getattr(mod, bad)
    with pytest.raises(AttributeError) as e:
        nn.zzzzzzzz
    assert "did you mean" not in str(e.value)
    assert not hasattr(nn, "zzzzzzzz") and hasattr(nn, "Linear")


def test_a_device_name_from_another_framework_names_the_executor_one():
    with pytest.raises(ValueError, match="'cuda' is the compiled executor's name"):
        truestar.train_step(loss, optim.AdamW(lr=1e-3), executor="gpu")

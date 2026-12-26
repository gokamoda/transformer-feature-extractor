import warnings
from types import SimpleNamespace

import pytest
import torch
from transformers.pytorch_utils import Conv1D

from feature_extractor.models import (
    get_absolute_pos_embedding_module,
    get_modules,
    get_o_proj_module,
    get_word_embedding_module,
)
from feature_extractor.models.architecture import BaseModelArchitecture
from feature_extractor.models.gpt2 import GPT2Architecture
from feature_extractor.models.qwen3 import Qwen3Architecture


def test_get_embedding_modules_return_independent_copies():
    word_embeddings = torch.nn.Embedding(10, 4)
    position_embeddings = torch.nn.Embedding(20, 4)
    model = SimpleNamespace(
        transformer=SimpleNamespace(wte=word_embeddings, wpe=position_embeddings)
    )
    architecture = GPT2Architecture()

    word_copy = get_word_embedding_module(architecture, model=model)
    position_copy = get_absolute_pos_embedding_module(architecture, model=model)

    assert isinstance(word_copy, torch.nn.Embedding)
    assert isinstance(position_copy, torch.nn.Embedding)
    assert word_copy is not word_embeddings
    assert position_copy is not position_embeddings
    assert torch.equal(word_copy.weight, word_embeddings.weight)
    assert torch.equal(position_copy.weight, position_embeddings.weight)


def test_get_absolute_pos_embedding_module_requires_architecture_field():
    with pytest.raises(AssertionError, match="absolute_pos_embedding_field"):
        get_absolute_pos_embedding_module(
            BaseModelArchitecture(),
            model=SimpleNamespace(model=SimpleNamespace()),
        )


def test_get_o_proj_module_does_not_print_cuda_memory(capsys):
    output_projection = torch.nn.Linear(4, 4)
    model = SimpleNamespace(
        transformer=SimpleNamespace(
            h=[SimpleNamespace(attn=SimpleNamespace(c_proj=output_projection))]
        )
    )

    output_copy = get_o_proj_module(GPT2Architecture(), layer_index=0, model=model)

    assert output_copy is not output_projection
    assert capsys.readouterr().out == ""


def _fake_qwen3():
    attn = SimpleNamespace(
        q_proj=torch.nn.Linear(4, 4),
        k_proj=torch.nn.Linear(4, 4),
        v_proj=torch.nn.Linear(4, 4),
        o_proj=torch.nn.Linear(4, 4),
        q_norm=torch.nn.LayerNorm(4),
        k_norm=torch.nn.LayerNorm(4),
    )
    layer = SimpleNamespace(self_attn=attn, input_layernorm=torch.nn.LayerNorm(4))
    return SimpleNamespace(
        model=SimpleNamespace(
            embed_tokens=torch.nn.Embedding(10, 4),
            rotary_emb=torch.nn.Identity(),
            layers=[layer],
        )
    )


def _fake_gpt2():
    attn = SimpleNamespace(c_attn=Conv1D(12, 4), c_proj=Conv1D(4, 4))
    return SimpleNamespace(
        transformer=SimpleNamespace(
            wpe=torch.nn.Embedding(10, 4), h=[SimpleNamespace(attn=attn)]
        )
    )


# The 7 places that load a model from model_name, one call each.
LOADING_CALLS = {
    "_get_model_level_module": (
        Qwen3Architecture,
        _fake_qwen3,
        get_modules.get_word_embedding_module,
    ),
    "get_pre_attn_norm_module": (
        Qwen3Architecture,
        _fake_qwen3,
        lambda a, **kw: get_modules.get_pre_attn_norm_module(a, 0, **kw),
    ),
    "_get_attn_norm_module": (
        Qwen3Architecture,
        _fake_qwen3,
        lambda a, **kw: get_modules.get_q_norm_module(a, 0, **kw),
    ),
    "get_qkv_proj_module_gpt2": (
        GPT2Architecture,
        _fake_gpt2,
        lambda a, **kw: get_modules.get_qkv_proj_module_gpt2(a, 0, ["q_proj"], **kw),
    ),
    "get_qkv_proj_module_independent_linear": (
        Qwen3Architecture,
        _fake_qwen3,
        lambda a, **kw: get_modules.get_qkv_proj_module_independent_linear(
            a, 0, ["q_proj"], **kw
        ),
    ),
    "get_o_proj_module": (
        Qwen3Architecture,
        _fake_qwen3,
        lambda a, **kw: get_modules.get_o_proj_module(a, 0, **kw),
    ),
    "get_rope_module": (
        Qwen3Architecture,
        _fake_qwen3,
        get_modules.get_rope_module,
    ),
}


@pytest.mark.parametrize("name", list(LOADING_CALLS))
def test_model_name_warns(monkeypatch, name):
    architecture, fake_model, call = LOADING_CALLS[name]
    model = fake_model()
    monkeypatch.setattr(
        get_modules, "load_causal_model", lambda model_name, device="auto": model
    )

    with pytest.warns(FutureWarning, match="`model_name` is deprecated"):
        call(architecture(), model_name="dummy")


@pytest.mark.parametrize("name", list(LOADING_CALLS))
def test_model_does_not_warn(monkeypatch, name):
    architecture, fake_model, call = LOADING_CALLS[name]

    def fail(*args, **kwargs):
        raise AssertionError("load_causal_model must not be called")

    monkeypatch.setattr(get_modules, "load_causal_model", fail)

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        call(architecture(), model=fake_model())


def test_model_name_warning_points_at_the_caller(monkeypatch):
    monkeypatch.setattr(
        get_modules,
        "load_causal_model",
        lambda model_name, device="auto": _fake_qwen3(),
    )

    with pytest.warns(FutureWarning) as record:
        get_modules.get_v_proj_module(Qwen3Architecture(), 0, model_name="dummy")

    assert record[0].filename == __file__

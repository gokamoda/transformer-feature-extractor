from typing import Any, cast

import pytest
import torch

from feature_extractor.models import SUPPORTED_MODELS, load_causal_model, load_tokenizer
from feature_extractor.models.load import resolve_device


@pytest.mark.parametrize("model_name", list(SUPPORTED_MODELS))
def test_load_models(model_name):
    model = load_causal_model(model_name)
    assert model is not None


@pytest.mark.parametrize("model_name", list(SUPPORTED_MODELS))
def test_load_tokenizers(model_name):
    tokenizer = load_tokenizer(model_name)
    assert tokenizer is not None


def test_gpt2_gets_bos_and_left_padding():
    tokenizer = load_tokenizer("openai-community/gpt2")
    ids = tokenizer("Tokyo")["input_ids"]
    assert tokenizer.convert_ids_to_tokens(ids)[0] == "<|endoftext|>"
    assert tokenizer.padding_side == "left"
    assert tokenizer.pad_token_id == tokenizer.eos_token_id


def test_other_tokenizers_keep_their_tokens():
    from transformers import AutoTokenizer

    name = "HuggingFaceTB/SmolLM2-135M"
    plain = cast(Any, AutoTokenizer.from_pretrained(name))
    fixed = load_tokenizer(name)
    assert fixed("Tokyo")["input_ids"] == plain("Tokyo")["input_ids"]


def _set_available(monkeypatch, cuda: int, mps: bool):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda > 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(2, True, "cuda"), (0, True, "mps"), (0, False, "cpu")],
)
def test_auto_prefers_cuda_then_mps_then_cpu(monkeypatch, cuda, mps, expected):
    _set_available(monkeypatch, cuda=cuda, mps=mps)
    assert resolve_device("auto") == expected


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda", "cuda:1"])
def test_forced_device_is_kept(monkeypatch, device):
    _set_available(monkeypatch, cuda=2, mps=True)
    assert resolve_device(device) == device


@pytest.mark.parametrize("device", ["mps", "cuda", "cuda:0"])
def test_forced_device_raises_when_unavailable(monkeypatch, device):
    _set_available(monkeypatch, cuda=0, mps=False)
    with pytest.raises(ValueError, match="not available"):
        resolve_device(device)


@pytest.mark.parametrize("device", ["cuda:2", "cuda:x", "gpu"])
def test_invalid_device_raises(monkeypatch, device):
    _set_available(monkeypatch, cuda=2, mps=True)
    with pytest.raises(ValueError):
        resolve_device(device)


def test_load_on_cpu():
    model = load_causal_model("openai-community/gpt2", device="cpu")
    assert model.device.type == "cpu"


def _padded_gpt2_logits(model):
    tokenizer = load_tokenizer("openai-community/gpt2")
    batch = tokenizer(
        ["Hello, world!", "Testing MLP reconstruction now."],
        return_tensors="pt",
        padding=True,
    ).to(model.device)
    with torch.no_grad():
        logits = model(**batch).logits
    return logits[batch["attention_mask"].bool()]


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_mps_padding_gives_no_nan():
    model = load_causal_model("openai-community/gpt2", device="mps")
    assert model.config._attn_implementation == "eager"
    assert not torch.isnan(_padded_gpt2_logits(model)).any()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_mps_keeps_sdpa_when_not_forced():
    model = load_causal_model(
        "openai-community/gpt2", device="mps", force_eager_attn_on_mps=False
    )
    assert model.config._attn_implementation == "sdpa"

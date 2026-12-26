import tokenizer_tools
import torch
from transformers import (
    AutoModelForCausalLM,
    PreTrainedModel,
    TokenizersBackend,
)

from feature_extractor.logger import init_logging

logger = init_logging(__name__)


def resolve_device(device: str = "auto") -> str:
    """The device to load the model on.

    "auto" picks CUDA, then MPS, then CPU. "cpu", "mps", "cuda" and "cuda:N"
    force that device, and raise if it is not available."""
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if device == "cpu":
        return device
    if device == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("device='mps' was given, but MPS is not available.")
        return device
    if device == "cuda" or device.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise ValueError(f"device={device!r} was given, but CUDA is not available.")
        if device != "cuda":
            index = device.removeprefix("cuda:")
            if not index.isdigit() or int(index) >= torch.cuda.device_count():
                raise ValueError(
                    f"device={device!r} was given, but only "
                    f"{torch.cuda.device_count()} CUDA device(s) are available."
                )
        return device
    raise ValueError(
        f"Unknown device: {device!r}. Use 'auto', 'cpu', 'mps', 'cuda' or 'cuda:N'."
    )


def load_causal_model(
    model_name_or_path: str,
    device: str = "auto",
    force_eager_attn_on_mps: bool = True,
) -> PreTrainedModel:
    """Load the model on `device` (see `resolve_device`). With "auto" or
    "cuda" and more than one GPU, the model is split across them.

    On MPS, sdpa attention turns padded positions into NaN, and from the
    second layer on the NaN spreads to the real tokens. So on MPS the model
    uses eager attention unless `force_eager_attn_on_mps` is False."""
    device = resolve_device(device)
    kwargs = {}
    if device == "mps" and force_eager_attn_on_mps:
        kwargs["attn_implementation"] = "eager"
    if device == "cuda" and torch.cuda.device_count() > 1:
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, device_map="auto"
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **kwargs)
        model = model.to(device)  # type: ignore

    model.eval()
    logger.info(f"Model loaded on device: {model.device}")
    return model


def empty_device_cache() -> None:
    """Release cached memory on CUDA and MPS."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def load_tokenizer(model_name_or_path: str) -> TokenizersBackend:
    """The tokenizer of tokenizer-tools (shared with corpus-tools), padded on
    the left with EOS. tokenizer-tools fixes known problems: e.g. OpenAI's
    GPT-2 gets <|endoftext|> first, and rinna's Japanese GPT-2 lowercases."""
    tokenizer = tokenizer_tools.load_tokenizer(model_name_or_path, padding_side="left")
    assert isinstance(tokenizer, TokenizersBackend), (
        f"Expected tokenizer to be a TokenizersBackend, got {type(tokenizer)}"
    )
    tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer

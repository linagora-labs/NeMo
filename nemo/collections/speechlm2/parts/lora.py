# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import torch
from omegaconf import DictConfig, ListConfig
from peft import LoraConfig, get_peft_model
from transformers import PreTrainedModel

from nemo.collections.speechlm2.parts.pretrained import move_embedding
from nemo.utils import logging


def maybe_install_lora(model):
    """Add LoRA adapters to a model, using HuggingFace PEFT library."""
    if "lora" in model.cfg:
        assert hasattr(model, "cfg") and isinstance(model.cfg, DictConfig)
        assert hasattr(model, "llm") and isinstance(model.llm, PreTrainedModel)
        assert "prevent_freeze_params" in model.cfg and isinstance(model.cfg.prevent_freeze_params, (list, ListConfig))
        token_init = _trainable_tokens(model)
        # PEFT inspects get_input_embeddings() while wrapping the model, so temporarily
        # restore the embedding layer that SALM keeps outside the LLM for FSDP/TP.
        with move_embedding(model):
            extra = {"trainable_token_indices": _trainable_token_targets(model.llm, list(token_init))} if token_init else {}
            model.lora_config = LoraConfig(**model.cfg.lora, **extra)
            model.llm = get_peft_model(model.llm, model.lora_config)
            if token_init:
                # PEFT replaced the embedding with a TrainableTokensWrapper inside the LLM; the
                # wrapper must be what SALM calls, or the input side ignores the trained rows.
                model.embed_tokens = model.llm.get_input_embeddings()
        model.cfg.prevent_freeze_params.append(r"^.+\.lora_.+$")
        if token_init:
            _init_trainable_tokens(model, token_init)
            # Row order of the trained values, for merges done from the saved weights alone
            # (assets/merge_lora_peft.py, the vLLM plugin).
            model.cfg.trainable_token_ids = list(token_init)
            model.cfg.prevent_freeze_params.append(r"^.+\.trainable_tokens_delta\..+$")
        logging.info(f"LoRA adapter installed: {model.lora_config}")


def _trainable_token_targets(llm: PreTrainedModel, ids: list[int]) -> list[int] | dict[str, list[int]]:
    """PEFT ``trainable_token_indices`` for the input embedding and the LM head.

    Tied weights: the bare list; PEFT wraps the embedding and ties the LM head to the same rows.
    Untied: both layers by name, each with its own trained rows (both merge exactly).
    """
    if llm.config.get_text_config().tie_word_embeddings:
        return ids
    names = {m: n for n, m in llm.named_modules()}
    return {names[llm.get_input_embeddings()]: ids, names[llm.get_output_embeddings()]: ids}


def _trainable_tokens(model) -> dict[int, str | None]:
    """Token id -> init text, from ``model.trainable_tokens``.

    ``model.trainable_tokens`` maps a token (one existing vocabulary entry, e.g. ``<unused8>``)
    to the text whose subword embeddings' mean initializes its row, or to null to start from
    the current row. Only these rows of the input embedding and, through weight tying, of the
    LM head are trained (PEFT ``trainable_token_indices``).
    """
    tokens = model.cfg.get("trainable_tokens", None)
    if not tokens:
        return {}
    assert "trainable_token_indices" not in model.cfg.lora, (
        "Set the tokens in model.trainable_tokens, not model.lora.trainable_token_indices."
    )
    out = {}
    for token, init_text in tokens.items():
        ids = model.tokenizer.tokens_to_ids([token])
        ids = [ids] if isinstance(ids, int) else ids
        assert len(ids) == 1 and ids[0] != model.tokenizer.unk_id and model.tokenizer.ids_to_tokens(ids) == [
            token
        ], f"trainable_tokens: {token!r} is not a single vocabulary entry"
        out[ids[0]] = init_text
    # Rows are saved in this order: sort by id, since a saved config may reorder the mapping
    # (HF exports write config.json with sorted keys).
    return dict(sorted(out.items()))


@torch.no_grad()
def _init_trainable_tokens(model, token_init: dict[int, str | None]) -> None:
    """Start each trained row from the mean of its init text's subword rows, in each trained layer.

    The base weights stay untouched: PEFT stores the trained rows' values apart and writes them
    over the base rows in forward, so ``merge_and_unload`` reproduces them exactly. A tied LM head
    shares the embedding's rows; an untied one has its own, started from its own subword rows.
    """
    lm_head = model.llm.get_base_model().lm_head
    layers = [("embed_tokens", model.embed_tokens)]
    if lm_head.token_adapter.tied_adapter is None:
        layers.append(("lm_head", lm_head))
    for layer_name, wrapper in layers:
        adapter = wrapper.token_adapter
        name = adapter.active_adapters[0]
        base = adapter.base_layer.weight
        values = adapter.trainable_tokens_delta[name]
        for row, (token_id, init_text) in enumerate(token_init.items()):
            assert adapter.token_indices[name][row] == token_id
            if init_text is None:
                continue
            ids = model.tokenizer.text_to_ids(init_text)
            assert ids, f"trainable_tokens: empty init text for token id {token_id}"
            # A renamed token matches its own text: "transcribe" would start from its own ~0 row.
            assert not set(ids) & set(token_init), (
                f"trainable_tokens: the init text {init_text!r} of token id {token_id} encodes to "
                f"trained tokens {model.tokenizer.ids_to_tokens(sorted(set(ids) & set(token_init)))}"
            )
            values[row] = base[ids].float().mean(0).to(values.dtype)
            logging.info(
                f"trainable token {model.tokenizer.ids_to_tokens([token_id])[0]} (id {token_id}, {layer_name}) "
                f"initialized from {model.tokenizer.ids_to_tokens(ids)}"
            )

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
"""Helpers for ``model.token_renames`` and ``model.trainable_tokens`` (see ``parts/lora.py``)."""
import json
from collections.abc import Mapping

import torch

TOKEN_ROWS_SUFFIX = ".token_adapter.trainable_tokens_delta.default"
TOKEN_BASE_SUFFIX = ".token_adapter.base_layer.weight"


def rename_tokens(hf_tokenizer, renames: Mapping[str, str] | None) -> None:
    """Give existing vocabulary entries new strings, keeping their ids (e.g. ``<unused8>`` -> ``<fr>``).

    Each new string becomes an added token (matched before pre-tokenization, so the text ``<fr>``
    encodes to that one id), not special, so decoding with ``skip_special_tokens`` keeps it.
    Idempotent: a tokenizer saved after renaming (an HF export) is left as is.

    Args:
        hf_tokenizer: A transformers fast tokenizer, changed in place.
        renames: Old token string -> new token string.
    """
    if not renames:
        return
    from tokenizers import Tokenizer

    state = json.loads(hf_tokenizer._tokenizer.to_str())
    vocab = state["model"]["vocab"]
    added = {a["id"]: a for a in state["added_tokens"]}
    changed = False
    for old, new in renames.items():
        if old not in vocab:
            assert new in vocab, f"token_renames: neither {old!r} nor {new!r} is in the vocabulary"
            continue
        assert new not in vocab, f"token_renames: {new!r} is already a vocabulary entry"
        token_id = vocab.pop(old)
        vocab[new] = token_id
        added[token_id] = {
            "id": token_id,
            "content": new,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": False,
        }
        changed = True
    if changed:
        state["added_tokens"] = sorted(added.values(), key=lambda a: a["id"])
        hf_tokenizer._tokenizer = Tokenizer.from_str(json.dumps(state))


def set_prepend_scheme(hf_tokenizer, scheme: str | None) -> None:
    """Set the ``prepend_scheme`` of the Metaspace pre-tokenizer and decoder (``model.tokenizer_prepend_scheme``).

    ``first`` (SentencePiece-like default) writes a ``▁`` before the first word of a text tokenized
    alone (``Bonjour`` -> ``▁Bonjour``) and drops it at decoding; ``never`` keeps the text as is, so
    a text tokenized alone gives the same tokens as inside the chat template. Idempotent.

    Args:
        hf_tokenizer: A transformers fast tokenizer, changed in place.
        scheme: ``first``, ``always`` or ``never``; None leaves the tokenizer as is.
    """
    if scheme is None:
        return
    from tokenizers import Tokenizer

    state = json.loads(hf_tokenizer._tokenizer.to_str())
    found = 0
    for part in ("pre_tokenizer", "decoder"):
        component = state.get(part) or {}
        for item in component.get("pretokenizers", component.get("decoders", [component])):
            if item.get("type") == "Metaspace":
                item["prepend_scheme"] = scheme
                found += 1
    assert found, "tokenizer_prepend_scheme: the tokenizer has no Metaspace pre-tokenizer or decoder"
    hf_tokenizer._tokenizer = Tokenizer.from_str(json.dumps(state))


def merge_trainable_token_rows(
    weights: Mapping[str, torch.Tensor], token_ids: list[int] | None
) -> dict[str, torch.Tensor]:
    """Write PEFT trainable-token rows into their base weights, giving plain layer names.

    ``X.token_adapter.base_layer.weight`` + ``X.token_adapter.trainable_tokens_delta.default``
    become ``X.weight``. The rows hold full values (not deltas), so this is an exact row copy.
    A weight-tied LM head has no base weight of its own in an export; its rows key is dropped.

    Args:
        weights: Tensor name -> tensor, e.g. a SALM state dict or HF export.
        token_ids: The trained token ids, in row order (``model.trainable_token_ids``).
    """
    rows = {k[: -len(TOKEN_ROWS_SUFFIX)]: k for k in weights if k.endswith(TOKEN_ROWS_SUFFIX)}
    if not rows:
        return dict(weights)
    assert token_ids, "the weights hold trainable-token rows but no trainable_token_ids was given"
    out = {}
    for name, tensor in weights.items():
        if name.endswith(TOKEN_ROWS_SUFFIX):
            continue
        if name.endswith(TOKEN_BASE_SUFFIX):
            prefix = name[: -len(TOKEN_BASE_SUFFIX)]
            values = weights[rows[prefix]]
            assert values.shape[0] == len(token_ids), (values.shape, len(token_ids))
            index = torch.tensor(token_ids, dtype=torch.long, device=tensor.device)
            tensor = tensor.index_copy(0, index, values.to(tensor))
            name = prefix + ".weight"
        out[name] = tensor
    return out

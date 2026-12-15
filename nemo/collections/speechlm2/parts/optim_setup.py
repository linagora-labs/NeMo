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
import re
from typing import Generator, Iterable

import torch
from lightning import LightningModule

from nemo.core.classes.common import safe_instantiate
from nemo.core.optim import patch_flashoptim_uneven_shard_support
from nemo.utils import logging


def configure_optimizers(model: LightningModule):
    """
    Re-usable optimizer configuration function for top-level PyTorch Lightning modules in this collection.
    It sets up parameter freezing, optimizer, and LR scheduler.

    The ``model`` object is expected to have a ``model.cfg`` attribute with OmegaConf configuration.
    The following fields are expected:

    * ``optimizer`` with hydra-style ``_target_`` pointing to optimizer class, and the remaining options
        passed directly to its ``__init__`` method.

    * (optional) ``freeze_params`` with a list of regex pattern for identifying frozen parameters.

    * (optional) ``prevent_freeze_params`` with a list of regex pattern for keeping specific parameters trainable
        (overrides ``freeze_params``).

    * (optional) ``lr_scheduler`` with hydra-style ``_target_`` pointing to LR scheduler class,
        and the remaining options passed directly to its ``__init__`` method.

    Returns:
        PyTorch Lightning Trainer-compatible dict with structure::

            {
                "optimizer": <optimizer>,
                "lr_scheduler": {"scheduler": <lr_scheduler>, "interval": "step", "frequency": 1}
            }

    """
    assert hasattr(model, "cfg"), "Expected `model.cfg` attribute to exist."
    assert "optimizer" in model.cfg, "Expected `model.cfg` to contain 'optimizer' configuration."
    parameters = freeze_and_subset(
        model.named_parameters(),
        exclude_patterns=model.cfg.get("freeze_params", []),
        keep_patterns=model.cfg.get("prevent_freeze_params", []),
    )
    parameters = _split_trainable_tokens_group(model, parameters)
    parameters = _split_param_lr_groups(model, parameters)
    optimizer = safe_instantiate(model.cfg.optimizer, parameters, _convert_='all')
    patch_flashoptim_uneven_shard_support(optimizer)
    ans = {"optimizer": optimizer}
    if "lr_scheduler" in model.cfg:
        lr_scheduler = safe_instantiate(model.cfg.lr_scheduler, optimizer)
        ans["lr_scheduler"] = {"scheduler": lr_scheduler, "interval": "step", "frequency": 1}
    return ans


def _split_trainable_tokens_group(model: LightningModule, parameters: Iterable[torch.nn.Parameter]):
    """Give the PEFT trainable-token rows (``model.trainable_tokens``) their own param group.

    These rows hold full embedding values (rms ~6e-3 on Luciole), not small deltas: the LoRA lr
    moves them by a whole row norm in a few dozen steps, and weight decay would pull them to 0.
    ``model.trainable_tokens_lr`` sets their lr; their weight decay is always 0.
    """
    lr = model.cfg.get("trainable_tokens_lr", None)
    if lr is None:
        return parameters
    tokens = {id(p) for n, p in model.named_parameters() if ".trainable_tokens_delta." in n}
    assert tokens, "trainable_tokens_lr is set but the model has no trainable_tokens"
    parameters = list(parameters)
    return [
        {"params": [p for p in parameters if id(p) not in tokens]},
        {"params": [p for p in parameters if id(p) in tokens], "lr": lr, "weight_decay": 0.0},
    ]


def _split_param_lr_groups(model: LightningModule, parameters):
    """Give the parameters matched by ``model.param_lrs`` (regex on the parameter name -> lr) their own
    param groups with that lr, e.g. ``{"^perception\\.encoder\\.layers\\.(22|23)\\.": 2e-5}``.

    The first matching pattern wins; a group keeps its other options (e.g. the trainable-token group's
    weight decay 0). The lr scheduler scales each group from its own lr.
    """
    lrs = model.cfg.get("param_lrs", None)
    if not lrs:
        return parameters
    patterns = [(re.compile(p), float(lr)) for p, lr in lrs.items()]
    names = {id(p): n for n, p in model.named_parameters()}
    groups = list(parameters)
    if not groups or not isinstance(groups[0], dict):
        groups = [{"params": groups}]
    out, counts = [], {p.pattern: 0 for p, _ in patterns}
    for group in groups:
        split = {None: []} | {p.pattern: [] for p, _ in patterns}
        for param in group["params"]:
            match = next((p for p, _ in patterns if p.match(names[id(param)])), None)
            split[None if match is None else match.pattern].append(param)
        if split[None]:
            out.append({**group, "params": split[None]})
        for p, lr in patterns:
            if split[p.pattern]:
                out.append({**group, "params": split[p.pattern], "lr": lr})
                counts[p.pattern] += sum(x.numel() for x in split[p.pattern])
    unmatched = [p for p, n in counts.items() if n == 0]
    assert not unmatched, f"param_lrs: patterns matching no trainable parameter: {unmatched}"
    for p, lr in patterns:
        logging.info(f"param_lrs: {counts[p.pattern]} parameters matching {p.pattern!r} at lr {lr}")
    return out


def configure_optimizers_exclude_norm_from_wd(model: LightningModule):
    """
    Advanced optimizer configuration function for top-level PyTorch Lightning modules.

    This function sets up parameter freezing and instantiates the optimizer and LR scheduler,
    but specifically separates parameters into two groups:
      1. Standard weights: Receive the configured weight decay.
      2. Biases and Normalization layers (e.g., LayerNorm): Receive 0.0 weight decay to improve
         mixed precision stability during training.

    The ``model`` object is expected to have a ``model.cfg`` attribute with OmegaConf configuration.
    The following fields are expected:

    * ``optimizer`` with hydra-style ``_target_`` pointing to optimizer class.
    * (optional) ``freeze_params`` with a list of regex patterns for identifying frozen parameters.
    * (optional) ``prevent_freeze_params`` with a list of regex patterns for keeping specific parameters trainable.
    * (optional) ``lr_scheduler`` with hydra-style ``_target_`` pointing to LR scheduler class.

    Returns:
        PyTorch Lightning Trainer-compatible dict with structure::

            {
                "optimizer": <optimizer>,
                "lr_scheduler": {"scheduler": <lr_scheduler>, "interval": "step", "frequency": 1}
            }
    """
    assert hasattr(model, "cfg"), "Expected `model.cfg` attribute to exist."
    assert "optimizer" in model.cfg, "Expected `model.cfg` to contain 'optimizer' configuration."

    # 1. Identify trainable parameters using the standard freezing logic
    trainable_params_gen = freeze_and_subset(
        model.named_parameters(),
        exclude_patterns=model.cfg.get("freeze_params", []),
        keep_patterns=model.cfg.get("prevent_freeze_params", []),
    )

    # freeze_and_subset yields parameters, but we need to track names to separate by norm/bias.
    # So we get the set of id(param) that are trainable to filter named_parameters.
    trainable_param_ids = {id(p) for p in trainable_params_gen}

    # 2. Identify layers for Weight Decay exclusion
    no_decay_keywords = ["bias", "norm", "layernorm"]

    decay_group = []
    no_decay_group = []
    no_decay_names = []
    total_trainable_layers = 0

    for name, param in model.named_parameters():
        if id(param) in trainable_param_ids:
            total_trainable_layers += 1
            if any(nd in name.lower() for nd in no_decay_keywords):
                no_decay_group.append(param)
                no_decay_names.append(name)
            else:
                decay_group.append(param)

    # Logging audit trail
    logging.info("=" * 70)
    logging.info("OPTIMIZER STRATEGY: Mixed Precision Stability")
    logging.info(f"Total Trainable Layers: {total_trainable_layers}")
    logging.info("-" * 70)
    logging.info(
        f"REGULARIZATION: Applying weight_decay={model.cfg.optimizer.get('weight_decay', 0.1)} "
        f"to {len(decay_group)} weight layers."
    )
    logging.info(f"STABILITY: Excluding {len(no_decay_names)} Normalization and Bias layers from weight decay.")

    for n in no_decay_names[:10]:
        logging.info(f"  [WD=0.0] -> {n}")
    if len(no_decay_names) > 10:
        logging.info(f"  ... (+ {len(no_decay_names) - 10} additional normalization/bias layers)")
    logging.info("=" * 70)

    # 3. Parameter Grouping
    # Note: We must exclude 'weight_decay' from the main config so we can apply it per-group
    # Hydra's instantiate will fail if we pass grouped dicts to the main positional argument
    # but weight_decay is also defined in model.cfg.optimizer.
    base_wd = model.cfg.optimizer.get("weight_decay", 0.01)
    optim_groups = [
        {"params": decay_group, "weight_decay": base_wd},
        {"params": no_decay_group, "weight_decay": 0.0},
    ]

    # 4. Instantiate via Hydra
    optimizer = safe_instantiate(model.cfg.optimizer, optim_groups, _convert_='all')
    patch_flashoptim_uneven_shard_support(optimizer)

    ans = {"optimizer": optimizer}
    if "lr_scheduler" in model.cfg:
        lr_scheduler = safe_instantiate(model.cfg.lr_scheduler, optimizer)
        ans["lr_scheduler"] = {"scheduler": lr_scheduler, "interval": "step", "frequency": 1}

    return ans


def freeze_and_subset(
    named_parameters: Iterable[tuple[str, torch.nn.Parameter]],
    exclude_patterns: list[str],
    keep_patterns: list[str] = None,
) -> Generator[torch.nn.Parameter, None, None]:
    """
    Utility used to freeze select model parameters, and skip them for the purpose
    of initializing an optimizer's parameter group.

    Args:
        named_parameters: The output of `torch.nn.Module.named_parameters()`
        exclude_patterns: A list of regex patterns matching parameter names to be frozen
            and excluded from optimization.
        keep_patterns: A list of regex patterns matching parameter names to be trained.
            This list overrides all matches to `exclude_patterns`.

    Returns:
        A generator over parameters, equivalent to calling `torch.nn.Module.parameters()`,
            that will be passed to the optimizer and trained.

    Example:

        >>> model = MyModel()
        ... # freeze all LLM parameters in "model.llm"
        ... params = freeze_and_subset(model.named_parameters(), [r'^llm\\.\\..+$'])
        ... optimizer = torch.optim.AdamW(params, lr=1e-3)

    """
    exclude_counter = {p: 0 for p in exclude_patterns}

    if not keep_patterns:
        keep_counter = {}

        def _must_keep(_) -> bool:
            return False

    else:
        keep_counter = {p: 0 for p in keep_patterns}
        compiled_keep_patterns = [re.compile(p) for p in keep_patterns]

        def _must_keep(name: str) -> bool:
            for p in compiled_keep_patterns:
                if p.match(name) is not None:
                    keep_counter[p.pattern] += 1
                    return True
            return False

    compiled_exclude_patterns = [re.compile(p) for p in exclude_patterns]

    def _exclude(name: str) -> bool:
        for p in compiled_exclude_patterns:
            if p.match(name) is not None:
                exclude_counter[p.pattern] += 1
                return True
        return False

    trainable, nontrainable = 0, 0
    for name, param in named_parameters:
        # Honor module-level freezing (e.g. ConformerMultiLayerFeatureExtractor freezes tail
        # layers in its __init__). Without this guard, a param with ``requires_grad=False`` that
        # no exclude regex matches would still be yielded into the optimizer — the optimizer
        # would then synthesize empty state for it at DCP load, causing "Missing key in
        # checkpoint state_dict" since the saved checkpoint has no state for never-trained params.
        if not param.requires_grad:
            nontrainable += param.numel()
            continue
        discard = False
        if _exclude(name) and not _must_keep(name):
            param.requires_grad = False
            discard = True
        if not discard:
            yield param
            trainable += param.numel()
        else:
            nontrainable += param.numel()
    total = trainable + nontrainable

    logging.info(f"Parameters | trainable={trainable} ({trainable / total:.2%}) | total={total}")

    if unused_excluded_patterns := [k for k, v in exclude_counter.items() if v == 0]:
        msg = "['" + "', '".join(unused_excluded_patterns) + "']"
        logging.warning(f"Parameter freezing patterns UNMATCHED against any parameter: {msg} (bad regexp?)")

    if unused_keep_patterns := [k for k, v in keep_counter.items() if v == 0]:
        msg = "['" + "', '".join(unused_keep_patterns) + "']"
        logging.warning(f"Parameter freeze-preventing patterns UNMATCHED against any parameter: {msg} (bad regexp?)")


def is_frozen(module: torch.nn.Module) -> bool:
    return all(not p.requires_grad for p in module.parameters())


def eval_frozen_submodules(module: torch.nn.Module) -> None:
    """Put the frozen part of a module in eval mode, keep the trainable part in train mode.

    A fully frozen submodule goes to eval: its BatchNorm running stats and its dropout stay as
    pretrained. A fully trainable one keeps the current mode. A partly trainable one is walked
    down; its parameter-free children (e.g. a dropout between layers) go to eval with the frozen part.
    """
    params = [p.requires_grad for p in module.parameters()]
    if not any(params):
        module.eval()
        return
    if all(params):
        return
    for child in module.children():
        eval_frozen_submodules(child)

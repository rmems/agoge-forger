from ..logging import logger

COMMON_LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _collect_model_leaf_modules(model):
    modules = set()
    for name, _ in model.named_modules():
        modules.add(name.split(".")[-1])
    return modules


def _module_matches_target(model, target):
    # PEFT list semantics: a target matches a module only by exact name or dotted suffix.
    # PEFT's inject_adapter skips the root module (named ""), so it can never match here,
    # otherwise an empty target would pass preflight and be silently dropped by PEFT.
    suffix = f".{target}"
    return any(
        name and (name == target or name.endswith(suffix)) for name, _ in model.named_modules()
    )


def _resolve_auto_common_targets(requested_targets, model_modules):
    candidates = requested_targets if requested_targets else COMMON_LORA_TARGETS
    common_set = set(COMMON_LORA_TARGETS)
    valid_targets = [t for t in candidates if t in common_set and t in model_modules]
    if not valid_targets:
        logger.warning("No common projection targets found. Proceeding with caution.")
    return valid_targets


def _resolve_explicit_targets(requested_targets, model, mode):
    valid_targets = []
    for target in requested_targets:
        if _module_matches_target(model, target):
            valid_targets.append(target)
            continue
        logger.warning(f"Target module '{target}' not found in model.")
        if mode == "explicit":
            raise ValueError(f"Explicit target module '{target}' does not exist in the model.")
    return valid_targets


def validate_lora_targets_exist(model, lora_config):
    mode = getattr(lora_config, "target_modules_mode", "auto_common")
    requested_targets = lora_config.target_modules

    if mode == "discover_required" and not requested_targets:
        raise ValueError(
            "target_modules_mode is discover_required but no target_modules were provided."
        )

    model_modules = _collect_model_leaf_modules(model)
    if mode == "auto_common":
        valid_targets = _resolve_auto_common_targets(requested_targets, model_modules)
    else:
        valid_targets = _resolve_explicit_targets(requested_targets, model, mode)

    if not valid_targets:
        raise ValueError("No valid LoRA target modules found or configured.")

    logger.info(f"Validated target modules: {valid_targets}")
    return valid_targets

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from .adapter_targets import validate_lora_targets_exist


def prepare_peft_model(config, model):
    if config.training.gradient_checkpointing:
        model.config.use_cache = False

    if config.quantization.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=config.training.gradient_checkpointing
        )

    target_modules = validate_lora_targets_exist(model, config.lora)
    peft_config = LoraConfig(
        r=config.lora.lora_r,
        lora_alpha=config.lora.lora_alpha,
        lora_dropout=config.lora.lora_dropout,
        target_modules=target_modules,
        task_type="CAUSAL_LM",
        revision=config.revision,
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    return model

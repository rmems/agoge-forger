"""Environment and artifact inspection commands."""

import json

import typer

from ..logging import logger
from ..path_safety import resolve_existing_path
from ._app import CLI_PATH_ERRORS, app, exit_on_error

_MODEL_ID_HELP = "Hugging Face model ID"
_TRUST_REMOTE_CODE_HELP = "Trust remote code from the model repo"


@app.command()
def check_torch():
    """Check PyTorch/CUDA environment."""

    from ..backends.torch_backend import check_torch_env

    check_torch_env()


@app.command()
def inspect_model(
    model_id: str = typer.Option(..., help=_MODEL_ID_HELP),
    trust_remote_code: bool = typer.Option(False, help=_TRUST_REMOTE_CODE_HELP),
):
    """Inspect model architecture (loads weights)."""

    from ..models.inspect import inspect_model as _inspect_model

    _inspect_model(model_id, trust_remote_code)


@app.command()
def model_metadata(
    model_id: str = typer.Option(..., help=_MODEL_ID_HELP),
    trust_remote_code: bool = typer.Option(False, help=_TRUST_REMOTE_CODE_HELP),
):
    """Inspect model metadata without loading weights."""

    from ..models.metadata import get_model_config_metadata

    meta = get_model_config_metadata(model_id, trust_remote_code)
    logger.info(json.dumps(meta, indent=2))


@app.command()
def inspect_lora_targets(
    model_id: str = typer.Option(..., help=_MODEL_ID_HELP),
    out: str = typer.Option(None, help="Output JSON path"),
    trust_remote_code: bool = typer.Option(False, help=_TRUST_REMOTE_CODE_HELP),
):
    """Inspect model for potential LoRA targets."""

    from ..models.lora_targets import inspect_lora_targets as _inspect_lora_targets

    _inspect_lora_targets(model_id, trust_remote_code, out)


@app.command()
def inspect_safetensors(path: str = typer.Option(..., help="Path to safetensors file")):
    """Inspect a safetensors file."""

    from ..artifacts.safetensors_io import inspect_safetensors_file

    try:
        safe_path = str(resolve_existing_path(path, must_be_file=True))
        info = inspect_safetensors_file(safe_path)
    except CLI_PATH_ERRORS as e:
        exit_on_error(e)
    except Exception as e:  # noqa: BLE001
        # safetensors raises its own SafetensorError for a malformed header, which
        # is not an OSError and so slips past inspect_safetensors_file's own
        # handling. A corrupt file is an operator-facing error, not a traceback.
        exit_on_error(e)
    logger.info(json.dumps(info, indent=2))

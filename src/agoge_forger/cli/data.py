"""Dataset statistics and immutable split materialization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import typer

from ..logging import logger
from ..path_safety import resolve_absent_output_directory, resolve_existing_path
from ._app import CLI_PATH_ERRORS, app, exit_on_error

if TYPE_CHECKING:
    from ..data.mixture_contract import MixtureManifest
    from ..data.split_contract import SplitManifest, SplitMaterializationSpec


@app.command()
def dataset_stats(
    path: str = typer.Option(..., help="Path to JSONL dataset"),
    model_id: str = typer.Option(..., help="Model ID for tokenizer"),
    trust_remote_code: bool = typer.Option(False, help="Trust remote code from the model repo"),
    revision: str | None = typer.Option(
        None, help="Hub commit, tag, or branch to pin the tokenizer download to"
    ),
):
    """Get dataset token statistics."""

    from ..data.datasets import dataset_stats as _dataset_stats

    safe_path = str(resolve_existing_path(path, must_be_file=True))
    _dataset_stats(safe_path, model_id, trust_remote_code=trust_remote_code, revision=revision)


@dataclass(frozen=True)
class _FreezeSplitOptions:
    source_repository: str
    source_revision: str
    dataset_version: str
    source_path: str
    seed: int
    salt: str
    train_weight: int
    validation_weight: int
    held_out_weight: int
    canonical_id_field: str
    lineage_id_field: str
    group_id_field: str


@app.command("freeze-split")
def freeze_split(
    source: str = typer.Option(..., help="Versioned curated source JSONL"),
    source_path: str = typer.Option(
        ...,
        help="Canonical repository-relative path of the source at --source-revision",
    ),
    output_dir: str = typer.Option(..., help="New immutable snapshot directory"),
    source_repository: str = typer.Option(...),
    source_revision: str = typer.Option(...),
    dataset_version: str = typer.Option(...),
    seed: int = typer.Option(...),
    salt: str = typer.Option(...),
    train_weight: int = typer.Option(80),
    validation_weight: int = typer.Option(10),
    held_out_weight: int = typer.Option(10),
    canonical_id_field: str = typer.Option("canonical_id"),
    lineage_id_field: str = typer.Option("lineage_id"),
    group_id_field: str = typer.Option("group_id"),
):
    """Materialize an immutable three-way SFT split from a pinned local source."""

    from ..data.split_contract import materialize_split

    try:
        safe_source = resolve_existing_path(source, must_be_file=True)
        safe_output = resolve_absent_output_directory(output_dir)
        spec = _freeze_split_spec(
            _FreezeSplitOptions(
                source_repository=source_repository,
                source_revision=source_revision,
                dataset_version=dataset_version,
                source_path=source_path,
                seed=seed,
                salt=salt,
                train_weight=train_weight,
                validation_weight=validation_weight,
                held_out_weight=held_out_weight,
                canonical_id_field=canonical_id_field,
                lineage_id_field=lineage_id_field,
                group_id_field=group_id_field,
            )
        )
        manifest = materialize_split(safe_source, safe_output, spec)
    except CLI_PATH_ERRORS as e:
        exit_on_error(e)
    else:
        _log_freeze_split(manifest, str(safe_output))


def _freeze_split_spec(options: _FreezeSplitOptions) -> SplitMaterializationSpec:
    from ..data.split_contract import CanonicalIdentityPolicy, SplitMaterializationSpec, SplitPolicy

    return SplitMaterializationSpec(
        source_repository=options.source_repository,
        source_revision=options.source_revision,
        dataset_version=options.dataset_version,
        source_path=options.source_path,
        split_policy=SplitPolicy(
            seed=options.seed,
            salt=options.salt,
            weights={
                "train": options.train_weight,
                "validation": options.validation_weight,
                "held_out": options.held_out_weight,
            },
        ),
        canonical_identity=CanonicalIdentityPolicy(
            canonical_id_field=options.canonical_id_field,
            lineage_id_field=options.lineage_id_field,
            group_id_field=options.group_id_field,
            content_hash_policy="normalized-training-payload-v1",
        ),
    )


def _log_freeze_split(manifest: SplitManifest, output_dir: str) -> None:
    from ..data.split_contract import SPLIT_NAMES

    logger.info(
        "source: %s@%s:%s",
        manifest.source.repository,
        manifest.source.revision,
        manifest.source.path,
    )
    logger.info("wrote %s/split_manifest.json", output_dir)
    logger.info("wrote %s/split_report.md", output_dir)
    counts = ", ".join(f"{name}={manifest.splits[name].record_count}" for name in SPLIT_NAMES)
    logger.info("counts: %s", counts)


@app.command("compose-mixture")
def compose_mixture_command(
    spec: str = typer.Option(..., help="Pinned mixture composition spec JSON"),
    output_dir: str = typer.Option(..., help="New immutable mixture snapshot directory"),
):
    """Compose frozen splits under an exact accepted-token budget."""

    from ..data.mixture_contract import compose_mixture, load_mixture_spec

    try:
        spec_path = resolve_existing_path(spec, must_be_file=True)
        safe_output = resolve_absent_output_directory(output_dir)
        composition = load_mixture_spec(spec_path)
        manifest = compose_mixture(composition, safe_output, spec_dir=spec_path.parent)
    except CLI_PATH_ERRORS as e:
        exit_on_error(e)
    else:
        _log_compose_mixture(manifest, str(safe_output))


def _log_compose_mixture(manifest: MixtureManifest, output_dir: str) -> None:
    logger.info("arm: %s", manifest.policy.experiment_arm)
    logger.info("wrote %s/mixture_manifest.json", output_dir)
    logger.info("wrote %s/mixture.jsonl", output_dir)
    logger.info("wrote %s/mixture_report.md", output_dir)
    counts = ", ".join(
        f"{source.source_id}={source.example_count}/{source.accepted_tokens}t"
        for source in manifest.sources
    )
    logger.info("sources: %s", counts)

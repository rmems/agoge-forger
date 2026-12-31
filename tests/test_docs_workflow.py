import re
from pathlib import Path


def test_readme_distinguishes_checkpoint_adapter_and_merged_artifact():
    with open("README.md") as handle:
        readme = handle.read()

    assert "`checkpoint-*` directories are trainer recovery snapshots" in readme
    assert "The adapter saved at `adapters/<run_name>` is the LoRA output" in readme
    assert "The merged model under `merged/<run_name>` is the single final artifact" in readme


def test_completed_orders_lesson_links_to_existing_sources():
    lesson = Path("docs/completed-orders-lesson.md")
    links = re.findall(r"\]\((\.\./src/[^)#]+)", lesson.read_text(encoding="utf-8"))
    assert links
    assert not [link for link in links if not (lesson.parent / link).is_file()]

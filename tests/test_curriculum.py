"""Validate links and clean cells. Set RAS_RUN_NOTEBOOKS=1 for full fresh-kernel runs."""

import os
from pathlib import Path
import re

import nbformat
import pytest

ROOT = Path(__file__).parents[1]
BOOKS = ROOT / "notebooks"
LESSONS = sorted((BOOKS / "visualization").glob("V*.ipynb"))


def local_links(path, text):
    links = set()
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if "://" not in target and not target.startswith("#"):
            assert not Path(target).is_absolute()
            resolved = (path.parent / target.split("#")[0]).resolve()
            assert resolved.is_file(), f"broken link in {path.name}: {target}"
            links.add(resolved)
    return links


def test_index():
    index = BOOKS / "README.md"
    assert [path.name[:3] for path in LESSONS] == [f"V{i:02}" for i in range(1, 15)]
    assert set(LESSONS) <= local_links(index, index.read_text())


@pytest.mark.parametrize("path", [*BOOKS.glob("*.ipynb"), *LESSONS], ids=lambda p: p.stem)
def test_lesson(path):
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    assert len(book.cells) >= 4 and book.cells[0].cell_type == "markdown"
    links = set()
    for cell in book.cells:
        if cell.cell_type == "code":
            assert not cell.outputs and cell.execution_count is None
            compile(cell.source, path.name, "exec")
        else:
            links.update(local_links(path, cell.source))
    assert BOOKS / "README.md" in links
    assert any(p.suffix == ".ipynb" and p != path for p in links)
    if os.environ.get("RAS_RUN_NOTEBOOKS") == "1":
        from nbclient import NotebookClient

        NotebookClient(book, timeout=180, kernel_name="python3").execute(cwd=str(path.parent))
        expected = {"V10": 3, "V11": 1}.get(path.name[:3])
        if expected:
            assert (
                sum(
                    "window.__VISER_EMBED_DATA__" in output.get("data", {}).get("text/html", "")
                    for cell in book.cells
                    for output in cell.get("outputs", [])
                )
                == expected
            )

"""Check published notebooks. Set RAS_RUN_NOTEBOOKS=1 to reproduce them in memory."""

from base64 import b64decode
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


def check_outputs(book, path):
    widgets = book.metadata.get("widgets", {}).get("application/vnd.jupyter.widget-state+json", {})
    images = players = 0
    for cell in book.cells:
        if cell.cell_type != "code" or not cell.source.strip():
            continue
        assert cell.execution_count is not None, f"Unexecuted cell in {path.name}"
        previews = interactive = 0
        for output in cell.outputs:
            assert output.output_type != "error", output.get("evalue")
            data = output.get("data", {})
            if "image/png" in data and "text/html" not in data:
                assert b64decode(data["image/png"]).startswith(b"\x89PNG\r\n\x1a\n")
                previews += 1
            if "window.__VISER_EMBED_DATA__" in data.get("text/html", ""):
                assert "<iframe" in data["text/html"] and "srcdoc=" in data["text/html"]
                players += 1
                interactive += 1
            widget = data.get("application/vnd.jupyter.widget-view+json")
            if widget:
                assert widget["model_id"] in widgets["state"]
                interactive += 1
        assert previews >= interactive, f"Missing static preview in cell {cell.execution_count}"
        images += previews
    assert images, f"No visible figures in {path.name}"
    expected = {"V01": 2, "V10": 3, "V11": 1}.get(path.name[:3])
    if expected:
        assert players == expected


@pytest.mark.parametrize("path", [*BOOKS.glob("*.ipynb"), *LESSONS], ids=lambda p: p.stem)
def test_lesson(path):
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    assert len(book.cells) >= 4 and book.cells[0].cell_type == "markdown"
    links = set()
    for cell in book.cells:
        if cell.cell_type == "code":
            compile(cell.source, path.name, "exec")
        else:
            links.update(local_links(path, cell.source))
    assert BOOKS / "README.md" in links
    assert any(p.suffix == ".ipynb" and p != path for p in links)
    check_outputs(book, path)
    if os.environ.get("RAS_RUN_NOTEBOOKS") == "1":
        from nbclient import NotebookClient

        book.metadata.pop("widgets", None)
        NotebookClient(book, timeout=180, kernel_name="python3").execute(
            cwd=str(path.parent), env={**os.environ, "RAS_NOTEBOOK_PREVIEWS": "1"}
        )
        check_outputs(book, path)

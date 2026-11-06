import ast
import json

from ctail.utils.paths import REPO_ROOT

NB = REPO_ROOT / "notebooks" / "kaggle_runner.ipynb"


def test_kaggle_notebook_cells_parse_and_commands_are_code():
    cells = json.loads(NB.read_text())["cells"]
    for i, cell in enumerate(cells):
        src = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            # a command saved as markdown is silently skipped by Kaggle (the E1 queue was, until Nov 6)
            assert "sh(" not in src and not src.lstrip().startswith(("!", "import ")), f"cell {i} is code saved as markdown"
        else:
            ast.parse("\n".join("pass" if line.lstrip().startswith("!") else line for line in src.splitlines()))
    assert any(c["cell_type"] == "code" and "run_queue.py" in "".join(c["source"]) for c in cells)

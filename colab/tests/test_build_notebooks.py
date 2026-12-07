import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from colab.tools.build_notebooks import build  # noqa: E402

SOURCE = """# %% [markdown]
# # Tiêu đề
# Mô tả bước.

# %%
x = 1

# %%
!pip -q install datasets
print(x)
"""


class BuildNotebookTest(unittest.TestCase):
    def test_build_three_cells(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "nb.py", Path(tmp) / "nb.ipynb"
            src.write_text(SOURCE, encoding="utf-8")
            build(src, dst)
            notebook = json.loads(dst.read_text(encoding="utf-8"))
        self.assertEqual(notebook["nbformat"], 4)
        self.assertEqual([cell["cell_type"] for cell in notebook["cells"]], ["markdown", "code", "code"])
        self.assertEqual("".join(notebook["cells"][0]["source"]), "# Tiêu đề\nMô tả bước.")
        self.assertEqual("".join(notebook["cells"][2]["source"]), "!pip -q install datasets\nprint(x)")
        self.assertEqual(notebook["metadata"]["accelerator"], "GPU")

    def test_scratch_notebook_cells(self):
        src = Path(__file__).resolve().parents[1] / "notebooks" / "src" / "04_scratch.py"
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "04_scratch.ipynb"
            build(src, dst)
            notebook = json.loads(dst.read_text(encoding="utf-8"))
        code = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
        for flag in ("--scratch M1", "--scratch M1L", "--scratch M2", "--scratch M2L"):
            self.assertIn(flag, code)
        for flag in ("--exp", "--tune", "--control", "--ablate", "--scratch M3", "--scratch M4", "pin_scratch_base"):
            self.assertNotIn(flag, code)


if __name__ == "__main__":
    unittest.main()

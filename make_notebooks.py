# %% [markdown]
# # make_notebooks — generate .ipynb twins of the `# %%` cell scripts
#
# Last modified: 260824
#
# Input : a..e *.py scripts (a_ through e_) in this folder (percent-format cells)
# Output: one .ipynb per script, same basename, kernel "Python (bobyard)"
# The .py files are the editable source — edit those, then rerun this script to
# regenerate the notebooks. Never edit the notebooks directly.

# %%
import pathlib
import re
import nbformat

BASE = pathlib.Path(__file__).resolve().parent
SCRIPTS = sorted(BASE.glob("[a-e]_*.py"))

for script in SCRIPTS:
    lines = script.read_text().splitlines()
    cells, kind, buffer = [], "code", []

    def flush():
        source = "\n".join(buffer).strip("\n")
        if not source:
            return
        if kind == "markdown":
            # strip the leading "# " comment prefix of markdown cells
            source = "\n".join(re.sub(r"^# ?", "", l) for l in source.splitlines())
            cells.append(nbformat.v4.new_markdown_cell(source))
        else:
            cells.append(nbformat.v4.new_code_cell(source))

    for line in lines:
        if line.startswith("# %% [markdown]"):
            flush(); kind, buffer = "markdown", []
        elif line.startswith("# %%"):
            flush(); kind, buffer = "code", []
        else:
            buffer.append(line)
    flush()

    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = {"name": "bobyard", "language": "python",
                                       "display_name": "Python (bobyard)"}
    out = script.with_suffix(".ipynb")
    nbformat.write(notebook, out)
    print(f"{script.name} -> {out.name}  ({len(cells)} cells)")

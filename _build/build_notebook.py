"""Assemble the Colab notebook (and a flat smoke-test script) from the part*.py sources.

Usage:  python build_notebook.py [--smoke-script OUT.py]
"""
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NB_PATH = os.path.join(ROOT, "PneumoPsychophysics_JCCE.ipynb")

parts = sorted(glob.glob(os.path.join(HERE, "part*.py")), key=lambda p: int(re.findall(r"part(\d+)", p)[0]))
src = "\n".join(open(p, encoding="utf-8").read().rstrip() + "\n" for p in parts)

cells, kind, buf = [], None, []

def flush():
    if kind is None:
        return
    lines = list(buf)
    while lines and not lines[-1].strip():
        lines.pop()
    while lines and not lines[0].strip():
        lines.pop(0)
    if not lines:
        return
    cid = f"cell-{len(cells):02d}"
    if kind == "markdown":
        lines = [re.sub(r"^# ?", "", l) for l in lines]
        cells.append({"cell_type": "markdown", "id": cid, "metadata": {},
                      "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]})
    else:
        cells.append({"cell_type": "code", "id": cid, "execution_count": None, "metadata": {}, "outputs": [],
                      "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]})

for line in src.splitlines():
    if line.startswith("# %%"):
        flush()
        kind, buf = ("markdown" if "[markdown]" in line else "code"), []
    else:
        buf.append(line)
flush()

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4", "toc_visible": True},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
      "cells": cells}
with open(NB_PATH, "w", encoding="utf-8") as fh:
    json.dump(nb, fh, indent=1, ensure_ascii=False)
print(f"wrote {NB_PATH}: {len(cells)} cells "
      f"({sum(c['cell_type'] == 'code' for c in cells)} code, {sum(c['cell_type'] == 'markdown' for c in cells)} markdown)")

if "--smoke-script" in sys.argv:
    out = sys.argv[sys.argv.index("--smoke-script") + 1]
    code = "\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    code = code.replace('PROFILE = "full"', 'PROFILE = "smoke"', 1)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(code)
    print("wrote smoke script", out)

"""Runs the examples of README.md and of the pages in this folder, and rewrites the output and the figures they show.

    python docs/run_examples.py [--merit PATH] [page ...]

Every ```python block is run, in order, in one namespace per page. The value of its last line goes into the ```text block that
follows it, and the variable `figure` into the image that follows it. The merit data are read from PATH if it is given,
instead of being downloaded."""

import argparse
import ast
import contextlib
import io
import re
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import didintpy

ROOT = Path(__file__).resolve().parent.parent
PAGES = ["README.md", "docs/examples.md", "docs/plotting.md"]
BLOCK = re.compile(r"```python\n(?P<code>.*?)```\n(?:\n```text\n.*?```\n)?(?P<image>\n!\[[^\]]*\]\((?P<file>[^)]+)\)\n)?", re.DOTALL)


def run(code, namespace):
    """Run a block of code, and return what it prints followed by the value of its last line."""
    tree = ast.parse(code)
    last = tree.body.pop() if isinstance(tree.body[-1], ast.Expr) else None
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(tree, "<example>", "exec"), namespace)
        if last is not None:
            value = eval(compile(ast.Expression(last.value), "<example>", "eval"), namespace)
            if value is not None:
                print(repr(value))
    return printed.getvalue()


def update(page):
    path, namespace = ROOT / page, {}

    def rewritten(block):
        output = run(block["code"], namespace)
        text = "```python\n" + block["code"] + "```\n"
        if output:
            text += "\n```text\n" + "\n".join(line.rstrip() for line in output.rstrip().split("\n")) + "\n```\n"
        if block["image"]:
            namespace["figure"].savefig(path.parent / block["file"], dpi=90)
            text += block["image"]
        plt.close("all")
        return text

    text, blocks = BLOCK.subn(rewritten, path.read_text(encoding="utf-8"))
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"{page}: {blocks} examples")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--merit")
    parser.add_argument("pages", nargs="*", default=PAGES)
    arguments = parser.parse_args()
    warnings.simplefilter("ignore", didintpy.DiDIntWarning)
    pd.set_option("display.width", 130, "display.max_columns", 20)
    read_csv = pd.read_csv
    if arguments.merit:
        pd.read_csv = lambda file, **kwargs: read_csv(arguments.merit if str(file).endswith("/merit.csv") else file, **kwargs)
    for name in arguments.pages:
        update(name)

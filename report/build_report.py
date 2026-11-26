"""Build report/main.tex into ../FDIC_report.pdf (pdflatex, bibtex, pdflatex twice) and print layout warnings.

TeX binaries are found on PATH, or in the directory given as the first argument.
"""
from pathlib import Path
import os
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
env = dict(os.environ, PATH=os.pathsep.join([*sys.argv[1:], os.environ["PATH"]]))
assert shutil.which("pdflatex", path=env["PATH"]), "pdflatex not found: pass the TeX bin directory as an argument"
for step in (["pdflatex", "-interaction=nonstopmode", "main.tex"], ["bibtex", "main"],
             ["pdflatex", "-interaction=nonstopmode", "main.tex"], ["pdflatex", "-interaction=nonstopmode", "main.tex"]):
    subprocess.run(step, cwd=HERE, env=env, stdout=subprocess.DEVNULL, check=step[0] == "bibtex")
log = (HERE / "main.log").read_text(errors="replace")
problems = [l for l in log.splitlines() if l.startswith(("Overfull", "LaTeX Warning: Reference", "LaTeX Warning: Citation", "!"))]
print("\n".join(problems) or "no overfull boxes, undefined references or errors")
shutil.copy(HERE / "main.pdf", HERE.parent / "FDIC_report.pdf")

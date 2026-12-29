"""Compile a LaTeX export and count its pages.

pdfLaTeX runs in a temporary folder, without shell escape, without access to files outside
the export and the TeX distribution, and with a time limit.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import warnings

_LABEL_RE = re.compile(r"\\newlabel\{((?:fig|tab):\d+|pf:body-end)\}\{\{.*?\}\{(\d+)\}", re.DOTALL)
_MAX_RUNS = 5
TIME_LIMIT = 120


def have_pdflatex() -> bool:
    return bool(shutil.which("pdflatex"))


def compile_latex(tex_path: str, pdf_path: str | None = None, style_dir: str = "") -> dict:
    """Compile *tex_path*; keep the PDF only at *pdf_path*.

    Returns ``{"pdf", "pages", "body_pages", "errors", "approximate"}``.  ``body_pages`` is
    the last page with text or a float before the reference list (0 when unknown);
    ``approximate`` is True when the venue's style file was not found next to the ``.tex``
    or in *style_dir*.
    """
    source_dir, name = os.path.split(os.path.abspath(tex_path))
    stem = os.path.splitext(name)[0]
    folders = [f for f in (source_dir, os.path.abspath(style_dir) if style_dir else "") if f]
    env = {**os.environ, "openin_any": "p", "openout_any": "p"}
    for variable in ("TEXINPUTS", "BIBINPUTS", "BSTINPUTS"):
        env[variable] = os.pathsep.join([".", *folders, os.environ.get(variable, "")])
    with tempfile.TemporaryDirectory() as work:
        shutil.copy(tex_path, work)
        shutil.copy(os.path.splitext(tex_path)[0] + ".bib", work)

        def run(*command) -> bool:
            try:
                subprocess.run(
                    command,
                    cwd=work,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=TIME_LIMIT,
                )
                return True
            except subprocess.TimeoutExpired:
                return False

        def read(extension: str) -> str:
            path = os.path.join(work, stem + extension)
            if not os.path.isfile(path):
                return ""
            with open(path, encoding="utf-8", errors="replace") as f:
                return f.read()

        finished, aux = True, None
        for _ in range(_MAX_RUNS):
            finished = run("pdflatex", "-no-shell-escape", "-interaction=nonstopmode", name)
            previous, aux = aux, read(".aux")
            if not finished or aux == previous:
                break
            if previous is None and r"\bibdata" in aux and shutil.which("bibtex"):
                run("bibtex", stem)
        log = read(".log")
        written = re.search(r"Output written on .*?\((\d+) page", log.replace("\n", ""))
        if written and pdf_path:
            shutil.copy(os.path.join(work, stem + ".pdf"), pdf_path)
    labels = {label: int(page) for label, page in _LABEL_RE.findall(aux or "")}
    with open(tex_path, encoding="utf-8") as f:
        after_list = f.read().partition(r"\label{pf:body-end}")[2]
    body = [page for label, page in labels.items() if f"\\label{{{label}}}" not in after_list]
    return {
        "pdf": pdf_path if written else None,
        "pages": int(written.group(1)) if written and finished else 0,
        "body_pages": max(body) if "pf:body-end" in labels and finished else 0,
        "errors": re.findall(r"^! (.*)$", log, re.MULTILINE)
        + ([] if finished else [f"stopped after {TIME_LIMIT} seconds"]),
        "approximate": ".sty is not next to the .tex" in log.replace("\n", ""),
    }


def measure_pages(paper_content: dict, journal: str, figures=None, style_dir: str = "") -> dict:
    """:func:`compile_latex` of the version that is submitted, without writing an export.

    A venue with anonymous review gets the author-blinded copy.
    """
    from utils.blind_copy import blind_copy
    from utils.guidelines import load_guideline
    from utils.latex_generator import generate_latex

    structure = load_guideline(journal).get("manuscript_structure") or {}
    with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if structure.get("anonymous_review"):
            paper_content = blind_copy(paper_content)
        tex, _bib = generate_latex(paper_content, journal, figures, output_dir=folder)
        return compile_latex(tex, style_dir=style_dir)

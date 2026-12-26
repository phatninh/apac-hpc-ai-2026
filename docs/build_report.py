"""Typeset the article and local figures with Pandoc and Typst."""

import argparse
from pathlib import Path
import re
import subprocess

DOCS = Path(__file__).resolve().parent
STYLE = r"""
#import "cover.typ": sleeve, ink, book, bold
#set document(title: "Beyond the fastest run: Tuning Qwen and OpenFOAM at APAC HPC-AI 2026",
              author: ("Ninh Hoang Tai Phat", "Tran Hai Dong"))
#let body = ("Segoe UI", "Libertinus Serif")
#sleeve("print")
#pagebreak()
#counter(page).update(1)
#let muted = rgb("475c63")
#set page(paper: "a4", margin: (x: 24mm, top: 19mm, bottom: 21mm),
  footer: text(size: 8.5pt, fill: muted)[Saigon Scalers · APAC HPC-AI 2026 #h(1fr) #if destination != none { link(destination)[Code, data and methods] } #h(1fr) #link("https://creativecommons.org/licenses/by/4.0/")[CC BY 4.0] #h(14pt) #context counter(page).display()])
#set text(font: body, size: 11.5pt, fill: rgb("20232a"), lang: "en")
#set par(leading: .59em, spacing: .86em)
#show heading: set text(font: book, weight: "regular", fill: ink, tracking: -0.02em)
#show heading.where(level: 2): set text(size: 26pt)
#show heading.where(level: 3): set text(font: bold, size: 14pt, tracking: 0em)
#show link: set text(fill: rgb("006553"))
#show emph: it => text(size: 10pt, fill: muted, style: "italic", it.body)
#set image(width: 100%)
#show table: set text(size: 10pt)
#set table.hline(stroke: .65pt + rgb("afbdc9"))
#set table(stroke: (x: none, top: none, bottom: .45pt + rgb("d6dde5")), inset: (x: 12pt, y: 3pt),
  fill: (_, y) => if y == 0 { rgb("edf2f7") })
"""


def build(repo_url=None):
    # Title and authors are typeset on the cover. Keep relative navigation on GitHub.
    source = (DOCS / "report.md").read_text(encoding="utf-8")
    source = source[source.index("## ") :]
    destination = "none"
    if repo_url:
        if not re.fullmatch(r"https://github\.com/[\w-]+/[\w.-]+", repo_url):
            raise ValueError("Expected an HTTPS GitHub repository URL")
        destination = f'"{repo_url}"'
        source = source.replace("](evidence.md#", f"]({repo_url}/blob/HEAD/docs/evidence.md#")
    else:
        source = re.sub(r"\[([^\]]+)\]\(evidence\.md#[\w-]+\)", r"\1", source)
    article = subprocess.run(
        ["pandoc", "-f", "gfm", "-t", "typst", "--wrap=none"],
        input=source,
        cwd=DOCS,
        check=True,
        stdout=subprocess.PIPE,
        encoding="utf-8",
    ).stdout
    # Keep each experiment with its plots.
    article = re.sub(r"^== ", "#pagebreak(weak: true)\n== ", article, flags=re.MULTILINE)
    # Keep each pair of vehicle views at a common scale.
    article = re.sub(
        r'(?m)^#box\((image\("figures/(?:drivaer|underbody|surface_mesh|wake_sign|wake_speed)\.png".*)\)$',
        r"#align(center, box(width: 77%, \1))",
        article,
    )
    article = re.sub(
        r'(?m)^#box\((image\("figures/(?:opening|joint|drag|presented)\.png".*)\)$',
        r"#align(center, box(width: 92%, \1))",
        article,
    )
    subprocess.run(
        ["typst", "compile", "-", "report.pdf"],
        cwd=DOCS,
        input=f"#let destination = {destination}\n" + STYLE + article,
        encoding="utf-8",
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-url", help="Public repository URL for the footer and methods links")
    build(parser.parse_args().repo_url)

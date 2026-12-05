"""Sphinx configuration file for the numthreads documentation.

Generate the documentation pages from the repository README. Convert GitHub's
named emojis and alerts for Sphinx, then use the doctoc links to name the pages
and rewrite internal anchors. Each second-level heading starts a page; the text
before the first heading becomes the introduction.
"""

from __future__ import annotations

import re
import sys
import textwrap
from pathlib import Path

import emoji

docs_path = Path(__file__).resolve().parent.parent
package_path = docs_path.parent
sys.path.insert(0, str(package_path))

import numthreads  # noqa: E402

project = "numthreads"
copyright = "2023, Bas Nijholt"  # noqa: A001
author = "Bas Nijholt"

version = numthreads.__version__
release = numthreads.__version__

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.autosectionlabel",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx.ext.napoleon",
    "myst_parser",
    "sphinx_autodoc_typehints",
]


autosectionlabel_maxdepth = 5
autosectionlabel_prefix_document = True
myst_heading_anchors = 0
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
master_doc = "index"
language = "en"
pygments_style = "sphinx"
html_theme = "furo"
htmlhelp_basename = "numthreadsdoc"
default_role = "autolink"
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
}
html_logo = "https://github.com/basnijholt/nijho.lt/raw/3986f45bae9ea4e834486eab4f7f6963d980c7b6/content/project/numthreads/featured.png"


_HEADING_RE = re.compile(r"^(#+)[ \t]+(.+)$", re.MULTILINE)


def change_alerts_to_admonitions(input_text: str) -> str:
    """Convert GitHub alerts to MyST admonitions."""
    # Splitting the text into lines
    lines = input_text.split("\n")

    # Placeholder for the edited text
    edited_text = []

    # Mapping of markdown markers to their new format
    mapping = {
        "IMPORTANT": "important",
        "NOTE": "note",
        "TIP": "tip",
        "WARNING": "caution",
    }

    # Variable to keep track of the current block type
    current_block_type = None

    for line in lines:
        # Check if the line starts with any of the markers
        if any(line.strip().startswith(f"> [!{marker}]") for marker in mapping):
            # Find the marker and set the current block type
            current_block_type = next(
                marker for marker in mapping if f"> [!{marker}]" in line
            )
            # Start of a new block
            edited_text.append("```{" + mapping[current_block_type] + "}")
        elif current_block_type and line.strip() == ">":
            # Empty line within the block, skip it
            continue
        elif current_block_type and not line.strip().startswith(">"):
            # End of the current block
            edited_text.append("```")
            edited_text.append(line)  # Add the current line as it is
            current_block_type = None  # Reset the block type
        elif current_block_type:
            # Inside the block, so remove '>' and add the line
            edited_text.append(line.lstrip("> ").rstrip())
        else:
            # Outside any block, add the line as it is
            edited_text.append(line)

    # Join the edited lines back into a single string
    return "\n".join(edited_text)


def fix_anchors_with_named_emojis(content: str) -> str:
    """Drop heading emoji names from doctoc's GitHub-style link targets."""
    for name in re.findall(r"^#{2,6} :([\w+-]+): ", content, re.MULTILINE):
        content = content.replace(f"](#{name}-", "](#")
    return content


def normalize_slug(slug: str) -> str:
    """Normalize a slug."""
    return "#" + slug[1:].lstrip("-").rstrip("-")


def split_markdown_by_headers(
    readme: str,
    links: dict[str, str],
) -> dict[str, str]:
    """Return page content keyed by the introduction and each section's slug."""
    sections = list(
        re.finditer(r"^## ([^\n]+).*?(?=^## |\Z)", readme, re.MULTILINE | re.DOTALL)
    )
    first_section = sections[0].start() if sections else len(readme)
    pages = {"introduction": f"# 🌟 Introduction\n\n{readme[:first_section].strip()}"}
    for i, section in enumerate(sections, start=1):
        heading = section[1].strip()
        if "Table of Contents" in heading:
            continue
        name = normalize_slug(links.get(heading, f"#section_{i}")).lstrip("#")
        pages[name] = section[0].strip()
    return pages


def extract_toc_links(readme: str) -> dict[str, str]:
    """Extract the doctoc heading-to-anchor mapping."""
    toc_start = "<!-- START doctoc generated TOC please keep comment here to allow auto update -->"
    toc_end = "<!-- END doctoc generated TOC please keep comment here to allow auto update -->"
    toc_section = re.search(f"{toc_start}(.*?){toc_end}", readme, re.DOTALL)
    if not toc_section:
        msg = "Table of Contents section not found."
        raise RuntimeError(msg)

    return {
        match.group(1).strip(): match.group(2)
        for match in re.finditer(r"- \[([^]]+)\]\(([^)]+)\)", toc_section[1])
    }


def decrease_header_levels(content: str) -> str:
    """Decrease the Markdown header levels by one, stopping at level one."""

    def lower_header_level(match: re.Match[str]) -> str:
        new_header_level = "#" * max(1, len(match[1]) - 1)
        return f"{new_header_level} {match[2]}"

    return _HEADING_RE.sub(lower_header_level, content)


def write_index_file(index_path: Path, pages: dict[str, str]) -> None:
    """Write the introduction and the generated pages into the Sphinx index."""
    content = textwrap.dedent(
        """
        ```{{include}} introduction.md
        ```

        ```{{toctree}}
        :hidden: true
        :maxdepth: 2
        :glob:

        {pages}
        reference/index
        ```
        """,
    ).format(pages="\n".join(pages))
    index_path.write_text(content, encoding="utf-8")


def process_readme_for_sphinx_docs(readme_path: Path, src_folder: Path) -> None:
    """Render the README as Sphinx pages and link them from the index."""
    readme = fix_anchors_with_named_emojis(readme_path.read_text(encoding="utf-8"))
    readme = emoji.emojize(readme, language="alias")
    readme = change_alerts_to_admonitions(readme).replace(
        "(example/",
        "(https://github.com/basnijholt/numthreads/tree/main/example/",
    )
    links = extract_toc_links(readme)
    pages = split_markdown_by_headers(readme, links)
    targets = {
        slug: f"{name}.md{normalize_slug(slug)}"
        for name, content in pages.items()
        for _, heading in _HEADING_RE.findall(content)
        if (slug := links.get(heading.strip())) is not None
    }

    for md_file in src_folder.glob("section_*.md"):
        md_file.unlink()
    for name, section in pages.items():
        content = decrease_header_levels(section)
        for slug, target in targets.items():
            content = content.replace(f"({slug})", f"({target})")
        (src_folder / f"{name}.md").write_text(content, encoding="utf-8")
    write_index_file(src_folder / "index.md", pages)


process_readme_for_sphinx_docs(package_path / "README.md", docs_path / "source")

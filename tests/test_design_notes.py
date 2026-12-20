"""Citations of the design notes resolve.

Code, tests, tools, skills and documents cite a design note in four forms
(docs/design/README.md, "The form of a note"):

- ``note.md, section N``: a heading of the note numbered N;
- ``note.md ID`` (or ``ID of note.md``): a decision or finding id of the note;
- ``note.md, row N``: a row of a table of the note;
- ``note.md, "Heading"``: a heading of the note, quoted.

Each must name something the note has, so that a note can be cut to what the
code does today without leaving a citation pointing at nothing. Links with a
heading anchor are checked by ``test_docs_links``. A mention that looks like a
citation but is in none of these forms (some cite a handoff or a plan) is
printed and does not fail.

A note is held to a length (docs/design/README.md, "The form of a note"): a
note at or under its cap stays there; a note still above it, listed in
tests/doc_budget.json with its length when the cap was set, may not grow past
that length, and leaves the list when it is rewritten. The registers are limited
per row, not by length. The word count of each note and the anchors cited
from outside docs/ are printed as information.
"""

import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTES_DIR = ROOT / "docs" / "design"
SCOPE = ("src", "tests", "tools", ".agents", "AGENTS.md", "CONTRIBUTING.md", ".github", "docs", "findings")
SUFFIXES = {".py", ".md", ".yml", ".yaml", ".toml", ".txt"}
NOT_NOTES = {"README", "TEMPLATE"}

# The caps, and the notes still above them with their length when the cap was
# set, are in tests/doc_budget.json (tests/test_doc_budget.py keeps its numbers
# from rising). A note leaves NOT_YET_CUT in the pull request that rewrites it
# to its cap; until then it may not grow.
BUDGET = json.loads((ROOT / "tests" / "doc_budget.json").read_text(encoding="utf-8"))
CAP = BUDGET["design_note_words"]
LARGER_CAP = BUDGET["design_note_larger_cap"]
REGISTERS = set(BUDGET["registers"])
NOT_YET_CUT = BUDGET["design_notes_not_yet_cut"]
GROWTH = BUDGET["design_note_growth"]

ID = r"[A-Z]{1,3}\d+[a-z]?"
# A note's name, as a path, a bare name or a Markdown link to it.
NOTE = r"(?:\[`?(?:docs/design/)?(?P<{g}>[a-z_]+)\.md`?\]\([^)]*\)|`?(?:docs/design/)?(?P<{g}b>[a-z_]+)\.md`?)"
SEP = r",?\s+"
FORMS = {
    "section": re.compile(
        NOTE.format(g="n")
        + SEP
        + r"(?:sections?|§)\s*(?P<val>\d+(?:\.\d+)*(?:(?:,\s*|\s+and\s+|\s+to\s+)\d+(?:\.\d+)*)*)"
    ),
    "row": re.compile(NOTE.format(g="n") + SEP + r"rows?\s+(?P<val>\d+[a-z]?)\b"),
    "heading": re.compile(NOTE.format(g="n") + SEP + r"\"(?P<val>[^\"\n]{3,120})\""),
    "id": re.compile(NOTE.format(g="n") + SEP + r"(?:decisions?\s+)?(?P<val>" + ID + r")\b(?!\s+of\b)"),
    "id_of": re.compile(r"(?:decisions?\s+|finding\s+)?\b(?P<val>" + ID + r")\s+of\s+(?:the\s+)?" + NOTE.format(g="n")),
}
# A note followed closely by one of these words was meant as a citation.
CITATION_WORD = re.compile(NOTE.format(g="n") + r"[,\s]{1,3}(?:section|row|decision)s?\b")
FENCE = re.compile(r"```.*?```", re.S)
# A repository path, or a test file named alone, in AGENTS.md or a skill.
AGENT_PATH = re.compile(
    r"(?<![\w./-])(?:(?:src|tests|tools|docs|references|findings|\.agents|\.github)/[\w./-]*|test_\w+\.py)"
)


def notes():
    return {p.stem: p for p in NOTES_DIR.glob("*.md") if p.stem not in NOT_NOTES}


def scanned_files():
    try:
        out = subprocess.run(["git", "ls-files", *SCOPE], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        files = [ROOT / line for line in out.splitlines()]
    except (OSError, subprocess.CalledProcessError):
        files = [p for s in SCOPE for p in ((ROOT / s).rglob("*") if (ROOT / s).is_dir() else [ROOT / s])]
    return [p for p in files if p.is_file() and p.suffix in SUFFIXES and p.name != "test_design_notes.py"]


def note_name(m):
    return m.group("n") or m.group("nb")


def headings(text):
    return [m.group(1).strip() for m in re.finditer(r"^#+\s+(.*)$", FENCE.sub("", text), re.M)]


def titles(text):
    """Headings, the bold lead of a paragraph or list item, and the first cell of a table row."""
    text = FENCE.sub("", text)
    leads = re.findall(r"^\s*(?:[-*]\s+)?\*\*([^*\n]+)\*\*", text, re.M)
    cells = re.findall(r"^\|\s*([^|\n]+?)\s*\|", text, re.M)
    return headings(text) + leads + cells


def resolves(kind, text, value):
    """True when the note's text has what the citation names."""
    heads = headings(text)
    if kind == "section":
        for number in re.findall(r"\d+(?:\.\d+)*", value):
            pattern = re.compile(r"^(?:section\s+)?" + re.escape(number) + r"(?:\.|\s|$)", re.I)
            if not any(pattern.match(h) for h in heads):
                return False
        return True
    if kind == "row":
        return re.search(r"^\|\s*\**" + re.escape(value) + r"\**\s*\|", text, re.M) is not None
    if kind == "heading":
        want = re.sub(r"\W+", " ", value).strip().lower()
        return any(want and want in re.sub(r"\W+", " ", h).lower() for h in titles(text))
    v = re.escape(value)
    return (
        re.search(r"^\|\s*\**" + v + r"\**[\s|.:]", text, re.M) is not None
        or any(re.search(r"\b" + v + r"\b", h) for h in heads)
        or re.search(r"\*\*" + v + r"\b", text) is not None
        or re.search(r"^\s*[-*]\s+\**" + v + r"\b", text, re.M) is not None
    )


def citations():
    """Every citation in scope: (where, note, kind, value), and the mentions in no form."""
    known = notes()
    found, unparsed = [], []
    for path in scanned_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        rel = path.relative_to(ROOT)
        spans = []
        for kind, form in FORMS.items():
            for m in form.finditer(text):
                name = note_name(m)
                if name not in known:
                    continue
                line = text.count("\n", 0, m.start()) + 1
                found.append((f"{rel}:{line}", name, "id" if kind == "id_of" else kind, m.group("val")))
                spans.append((m.start(), m.end()))
        for m in CITATION_WORD.finditer(text):
            if note_name(m) in known and not any(a <= m.start() < b or a < m.end() <= b for a, b in spans):
                line = text.count("\n", 0, m.start()) + 1
                unparsed.append(f"{rel}:{line}: {text[m.start() : m.start() + 80].splitlines()[0]}")
    return found, unparsed


class DesignNoteCitations(unittest.TestCase):
    def test_citations_resolve(self):
        known = notes()
        texts = {name: path.read_text(encoding="utf-8") for name, path in known.items()}
        found, unparsed = citations()
        broken = [
            f"{where}: {name}.md {kind} {value}"
            for where, name, kind, value in found
            if not resolves(kind, texts[name], value)
        ]
        if unparsed:
            print(f"\n{len(unparsed)} mentions of a note in no citation form (not checked):", file=sys.stderr)
            for line in unparsed:
                print("  " + line, file=sys.stderr)
        self.assertGreater(len(found), 0, "no citations found: the patterns no longer match")
        self.assertEqual(broken, [], "citations of a design note that do not resolve:\n" + "\n".join(broken))

    def test_agent_paths_exist(self):
        """Each repository path and test file named in AGENTS.md and the skills exists."""
        files = [ROOT / "AGENTS.md", *sorted((ROOT / ".agents" / "skills").glob("*/SKILL.md"))]
        missing = []
        for path in files:
            text = re.sub(r"https?://\S+", " ", path.read_text(encoding="utf-8"))
            for m in AGENT_PATH.finditer(text):
                name = m.group(0).rstrip(".,:;")
                if text[m.end() : m.end() + 1] in ("<", "*", "$") or re.search(r"/[A-Z]+\.feb$", name):
                    continue  # a pattern or a placeholder, not a path
                target = ROOT / name if "/" in name else ROOT / "tests" / name
                if not target.exists():
                    missing.append(f"{path.relative_to(ROOT)}: {name}")
        self.assertEqual(missing, [], "paths named in AGENTS.md or a skill that do not exist:\n" + "\n".join(missing))

    def test_length(self):
        """Each note at or under its cap, or not longer than when the cap was set."""
        too_long = []
        for name, path in sorted(notes().items()):
            if name in REGISTERS:
                continue
            words = len(path.read_text(encoding="utf-8").split())
            limit = NOT_YET_CUT[name] + GROWTH if name in NOT_YET_CUT else LARGER_CAP.get(name, CAP)
            if words > limit:
                too_long.append(f"{name}.md: {words} words, limit {limit}")
        self.assertEqual(too_long, [], "design notes over their length:\n" + "\n".join(too_long))

    def test_word_counts(self):
        """Information only: the length of each note, and its anchors cited from outside docs/."""
        counts = sorted(((len(p.read_text(encoding="utf-8").split()), n) for n, p in notes().items()), reverse=True)
        print("\nwords per design note: " + ", ".join(f"{n} {c}" for c, n in counts), file=sys.stderr)
        print(f"total {sum(c for c, _ in counts)}", file=sys.stderr)
        found, _ = citations()
        outside = {}
        for where, name, kind, value in found:
            if not where.startswith("docs/"):
                outside.setdefault(name, set()).add(f"{kind} {value}")
        anchor_link = re.compile(r"\]\((?:\.\./)*(?:docs/design/)?([a-z_]+)\.md#([^)\s]+)\)")
        for path in scanned_files():
            rel = str(path.relative_to(ROOT))
            if path.suffix == ".md" and not rel.startswith("docs/"):
                for name, anchor in anchor_link.findall(path.read_text(encoding="utf-8", errors="replace")):
                    if name in notes():
                        outside.setdefault(name, set()).add(f"anchor #{anchor}")
        readme = ROOT / "README.md"
        for name, anchor in anchor_link.findall(readme.read_text(encoding="utf-8")):
            if name in notes():
                outside.setdefault(name, set()).add(f"anchor #{anchor}")
        for name in sorted(outside):
            print(f"cited from outside docs/: {name}.md: " + ", ".join(sorted(outside[name])), file=sys.stderr)


if __name__ == "__main__":
    unittest.main()

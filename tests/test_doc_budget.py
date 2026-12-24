"""The documentation budget: register rows and findings stay short, and no document keeps history.

Most of this repository is written by agents, and every change adds text. These
tests hold each kind of document to a limit so that it cannot grow back. The
limits and the lists of text written before them (each entry may shrink, never
grow) are in tests/doc_budget.json; test_limits_only_fall checks that no number
there rises and no list gains an entry against the merge base with origin/main.

When a test fails, cut or move text: the number to its test, the derivation to
the area's design note, the measurement to the commit body. Never raise a limit,
add an entry to a list, split a row or a record, or reword to get past a check.
A maintainer raises a limit with a `Budget-raise:` trailer in the commit, which
test_limits_only_fall then skips.

CONTRIBUTING.md is project policy: test_contributing_unchanged fails when it
differs from the merge base unless a commit carries a `Contributing-change:`
trailer, which only the maintainer adds.

AGENTS.md and the skills have no length limit: they direct the work, and no rule
should be cut to make room. Only the history check applies to them;
tests/test_design_notes.py checks that the paths they name exist.

Comments and docstrings of src/febio_warp are there so that a FEBio developer
can check the code. Four tests hold what can be tested of that:
test_febio_links (FEBio's source at the pinned commit), test_no_history_in_package,
test_long_code_says_what_it_computes, and test_citations_resolve with
test_headers_name_a_source. tests/febio_citations.json holds the FEBio files and
names that exist at the pinned commit; tools/check_febio_citations.py writes it.

Plain Python, standard library only.
"""

import ast
import importlib.util
import io
import json
import re
import subprocess
import tokenize
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "tests"
BUDGET_FILE = "tests/doc_budget.json"
REGISTERS = ("deviations.md", "beyond_febio.md")
GENERATED = re.compile(r"<!-- BEGIN GENERATED.*?<!-- END GENERATED[^>]*-->", re.S)
FENCE = re.compile(r"^```.*?^```", re.S | re.M)
ROW_ID = re.compile(r"^[A-Z]{0,3}\d+[a-z]?$")
TEST_NAME = re.compile(r"(?:tests/)?(test_\w+\.py)(?:::(\w+))?")

MONTH = r"(?-i:January|February|March|April|May|June|July|August|September|October|November|December)"
DATE_OR_ID = (
    r"\b\d{4}-\d{2}-\d{2}\b"
    rf"|\b{MONTH}\s+\d{{1,2}},?\s+\d{{4}}\b"
    rf"|\b\d{{1,2}}\s+{MONTH}\s+\d{{4}}\b"
    rf"|\b{MONTH}\s+\d{{4}}\b"
    r"|\bPR\s*#\s*\d+|\bPRs?\s+\d+"
    r"|\bpull\s+requests?\s+#?\d+"
    r"|\bHandoffs?\s+[A-Z]{1,3}\d*\b"
)
HISTORY = re.compile(
    DATE_OR_ID + r"|\b(?:previously|formerly|originally|used to (?:be|have)|earlier version|before this change)\b"
    rf"|\bas of\s+(?:\d{{4}}-\d{{2}}-\d{{2}}|{MONTH}|v?\d+\.\d+|version\b|release\b|(?:FEBio|Warp|cuDSS)\s+v?\d)"
    r"|\bwas\s+(?:changed|removed|replaced|renamed)\b",
    re.I,
)
# Text a history pattern must not see: URLs, link targets, paths into findings/.
URL = re.compile(r"https?://\S+")
MARKDOWN_TARGET = re.compile(r"\]\([^)]*\)")
FINDINGS_PATH = re.compile(r"\S*findings/\S*")

PACKAGE = ROOT / "src" / "febio_warp"
CITATIONS_FILE = "tests/febio_citations.json"
#: Where the package's links to FEBio's source point: "pin" (the commit `DEVELOP=` of tools/build_febio.sh) or
#: "develop". To change it, set it here and run `tools/check_febio_citations.py --to pin` or `--to develop`.
LINK_TARGET = "pin"
PACKAGE_HISTORY = re.compile(DATE_OR_ID, re.I)
STATUS = re.compile(r"\bTEMPLATE \(|\bStatus \(|\b(?:Not|not) final\b")
#: Code lines from which a function needs a comment: a Warp kernel or function, any other function.
LONG_KERNEL, LONG_FUNCTION = 10, 30
#: The folders whose module headers name a FEBio source, or say there is none.
MECHANICS = ("materials", "elements", "contact", "constraints", "assembly", "solvers")
FEBIO_LINK = re.compile(r"github\.com/febiosoftware/FEBio/(?:blob|tree)/([^/\s]+)/?([^\s)\"'>`]*)")
FEBIO_CLASS_OR_FILE = re.compile(r"\bFE(?!Bio)[A-Z0-9]\w+|\b\w+\.(?:cpp|h)\b|github\.com/febiosoftware/FEBio/")
COUNTERPART = re.compile(r"FEBio counterpart(.*?)(?:\n\s*\n|\Z)", re.S)
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def budget():
    return json.loads((ROOT / BUDGET_FILE).read_text(encoding="utf-8"))


def words(text):
    return len(text.split())


def table_rows(path):
    """(id, text) of each table row of a register, header and separator rows left out."""
    text = GENERATED.sub("", path.read_text(encoding="utf-8"))
    text = FENCE.sub("", text)
    lines = text.splitlines()
    rows, seen = [], {}
    for i, line in enumerate(lines):
        if not line.startswith("|"):
            continue
        if re.match(r"^\|[\s:|-]+\|?\s*$", line):
            continue
        if i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|?\s*$", lines[i + 1]):
            continue  # a header row
        first = line.strip("|").split("|")[0].strip().replace("*", "").replace("`", "")
        key = first if ROW_ID.match(first) else first[:40].strip()
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            key = f"{key}#{seen[key]}"
        rows.append((f"{path.name}:{key}", line))
    return rows


def register_rows():
    return [row for name in REGISTERS for row in table_rows(ROOT / "docs" / "design" / name)]


def row_words(line):
    return words(line.replace("|", " "))


def names_a_test(line):
    for m in TEST_NAME.finditer(line):
        path = TESTS / m.group(1)
        if not path.is_file():
            continue
        if m.group(2) is None or re.search(r"\b" + re.escape(m.group(2)) + r"\b", path.read_text(encoding="utf-8")):
            return True
    return False


def history_files():
    files = sorted((ROOT / "docs" / "design").glob("*.md")) + [ROOT / "AGENTS.md"]
    files += sorted((ROOT / ".agents" / "skills").glob("*/SKILL.md"))
    return files


def strip_standing_measurements(lines):
    """Blank the section headed "Standing measurements", down to the next heading of its level or above."""
    out, skip_level = [], None
    for line in lines:
        m = re.match(r"^(#+)\s+(.*)$", line)
        if m:
            level = len(m.group(1))
            if skip_level is not None and level <= skip_level:
                skip_level = None
            if skip_level is None and re.search(r"standing measurements", m.group(2), re.I):
                skip_level = level
        out.append("" if skip_level is not None else line)
    return out


def history_hits(path):
    text = path.read_text(encoding="utf-8")
    text = FENCE.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    lines = strip_standing_measurements(text.splitlines())
    hits = []
    for n, raw in enumerate(lines, 1):
        line = FINDINGS_PATH.sub(" ", MARKDOWN_TARGET.sub("]", URL.sub(" ", raw)))
        hits += [(n, m.group(0)) for m in HISTORY.finditer(line)]
    return hits


def citation_tool():
    """tools/check_febio_citations.py, for its reading of comments and citations."""
    path = ROOT / "tools" / "check_febio_citations.py"
    spec = importlib.util.spec_from_file_location("check_febio_citations", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def package_history_hits(path, tool):
    """(line of the comment or string, match) of each date, pull request, handoff id or status mark in a module."""
    source = path.read_text(encoding="utf-8")
    texts = tool.comment_blocks(source)
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            texts.append((node.lineno, node.value))
    hits = []
    for line, text in texts:
        joined = FINDINGS_PATH.sub(" ", URL.sub(" ", " ".join(text.split())))
        hits += [(line, m.group(0)) for pattern in (PACKAGE_HISTORY, STATUS) for m in pattern.finditer(joined)]
    return sorted(hits)


def is_warp_call(node):
    """Whether a node is `wp.kernel` or `wp.func`, called or not."""
    node = node.func if isinstance(node, ast.Call) else node
    return (
        isinstance(node, ast.Attribute)
        and node.attr in ("kernel", "func")
        and isinstance(node.value, ast.Name)
        and node.value.id == "wp"
    )


def undocumented_long_functions(source):
    """(qualified name, code lines) of each long function without a docstring or a comment at its head.

    Code lines are those of the body, without its docstring, comments and blank
    lines. A nested Python function is left out where the function around it is
    documented, a nested Warp kernel or function is not; so is `__init__` where
    its class has a docstring.
    """
    lines, comments, code = source.splitlines(), set(), set()
    layout = (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER)
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            if lines[token.start[0] - 1].lstrip().startswith("#"):
                comments.add(token.start[0])
        elif token.type not in layout:
            code.update(range(token.start[0], token.end[0] + 1))
    found = []

    def visit(parent, names, parent_documented):
        passed = {
            arg.id
            for call in ast.walk(parent)
            if isinstance(call, ast.Call) and is_warp_call(call)
            for arg in call.args
            if isinstance(arg, ast.Name)
        }
        for node in ast.iter_child_nodes(parent):
            if isinstance(node, ast.ClassDef):
                visit(node, [*names, node.name], False)
            elif isinstance(node, FUNCTIONS):
                name = [*names, node.name]
                has_docstring = ast.get_docstring(node) is not None
                first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
                signature = [n.end_lineno for n in ast.walk(node.args) if hasattr(n, "end_lineno")]
                signature += [node.lineno] + ([node.returns.end_lineno] if node.returns else [])
                opening = range(max(signature) + 1, node.body[0].lineno)
                documented = has_docstring or first - 1 in comments or any(n in comments for n in opening)
                body = node.body[1:] if has_docstring else node.body
                length = sum(n in code for n in range(body[0].lineno, node.end_lineno + 1)) if body else 0
                on_device = node.name in passed or any(is_warp_call(d) for d in node.decorator_list)
                if on_device:
                    exempt = False
                elif node.name == "__init__" and isinstance(parent, ast.ClassDef):
                    exempt = ast.get_docstring(parent) is not None
                else:
                    exempt = parent_documented
                if not documented and not exempt and length >= (LONG_KERNEL if on_device else LONG_FUNCTION):
                    found.append((".".join(name), length))
                visit(node, name, documented or parent_documented)
            else:
                visit(node, names, parent_documented)

    visit(ast.parse(source), [], False)
    return found


def rel(path):
    return path.relative_to(ROOT).as_posix()


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def branch_base(case):
    """The merge base of HEAD with origin/main, and the bodies of the commits since; skips the test without them."""
    try:
        head = git("rev-parse", "HEAD")
        base = git("merge-base", "HEAD", "origin/main")
    except (OSError, subprocess.CalledProcessError):
        case.skipTest("no git, or no origin/main to compare with")
    if head == base:
        case.skipTest("HEAD is the merge base with origin/main")
    return base, git("log", "--format=%B", f"{base}..HEAD")


class DocBudget(unittest.TestCase):
    def setUp(self):
        self.b = budget()

    def test_register_rows(self):
        limit, grandfathered = self.b["register_row_words"], self.b["rows_not_yet_cut"]
        bad = []
        for key, line in register_rows():
            n = row_words(line)
            allowed = grandfathered.get(key, limit)
            if n > allowed:
                bad.append(
                    f"row {key}: {n} words, limit {allowed}. Keep what differs, why, how to get FEBio's behavior, "
                    "and the test. Move the derivation to the area note and the number to its test. Do not split the row."
                )
        if bad:
            self.fail("\n" + "\n".join(bad))

    def test_register_rows_name_a_test(self):
        grandfathered = set(self.b["rows_without_test"])
        bad = [
            f"row {key} names no test. Name the existing test that holds it; if none exists, that is the gap."
            for key, line in register_rows()
            if key not in grandfathered and not names_a_test(line)
        ]
        if bad:
            self.fail("\n" + "\n".join(bad))

    def test_no_history(self):
        grandfathered = self.b["history_not_yet_cut"]
        bad = []
        for path in history_files():
            hits = history_hits(path)
            allowed = grandfathered.get(rel(path), 0)
            if len(hits) > allowed:
                bad.append(f"{rel(path)}: {len(hits)} history clauses, allowed {allowed}:")
                bad += [
                    f"  {rel(path)}:{n} '{match}': say what the code does now and delete the clause; git keeps "
                    "history. A measurement goes in its test or a finding."
                    for n, match in hits
                ]
        if bad:
            self.fail("\n" + "\n".join(bad))

    def test_finding_length(self):
        bad = []
        for path in sorted((ROOT / "findings").glob("20*.md")):
            n = words(path.read_text(encoding="utf-8"))
            limit = self.b["findings_not_yet_cut"].get(path.name, self.b["finding_words"])
            if n > limit:
                bad.append(
                    f"{rel(path)}: {n} words, limit {limit}. Keep the question, the answer in three lines, what it "
                    "was measured on, what would change it. Raw output goes in the commit body. Do not split the record."
                )
        limit = self.b["index_row_words"]
        for line in (ROOT / "findings" / "INDEX.md").read_text(encoding="utf-8").splitlines():
            if line.startswith("| 20"):
                n = row_words(MARKDOWN_TARGET.sub("]", line))
                if n > limit:
                    bad.append(f"findings/INDEX.md row '{line[:60]}...': {n} words, limit {limit}. Cut it to one line.")
        if bad:
            self.fail("\n" + "\n".join(bad))

    def test_febio_links(self):
        pin, release = citation_tool().pins()
        bad = []
        for path in sorted(PACKAGE.rglob("*.py")):
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                for ref, target in FEBIO_LINK.findall(line):
                    where = f"{rel(path)}:{n}"
                    if "#" in target:
                        bad.append(f"{where}: link the file without a line anchor, and cite FEClass::Method as text.")
                    if ref == release and "4.13.0" in line:
                        continue
                    if ref != (pin if LINK_TARGET == "pin" else "develop"):
                        bad.append(
                            f"{where}: the link names {ref}. Run tools/check_febio_citations.py --to {LINK_TARGET}; "
                            "after a move of the pin, read each file it prints before moving that link with --file."
                        )
        if bad:
            self.fail("\n" + "\n".join(bad))

    def test_no_history_in_package(self):
        tool, grandfathered = citation_tool(), self.b["package_history_not_yet_cut"]
        bad = []
        for path in sorted(PACKAGE.rglob("*.py")):
            hits = package_history_hits(path, tool)
            allowed = grandfathered.get(rel(path), 0)
            if len(hits) > allowed:
                bad.append(f"{rel(path)}: {len(hits)} dates, ids or status marks, allowed {allowed}:")
                bad += [f"  {rel(path)}:{n} '{match}': say what the code does now." for n, match in hits]
        if bad:
            self.fail("\n" + "\n".join(bad))

    def test_long_code_says_what_it_computes(self):
        grandfathered = set(self.b["long_code_without_comment"])
        bad = []
        for path in sorted(PACKAGE.rglob("*.py")):
            for name, length in undocumented_long_functions(path.read_text(encoding="utf-8")):
                key = f"{path.relative_to(PACKAGE).as_posix()}::{name}"
                if key not in grandfathered:
                    bad.append(
                        f"{key}: {length} code lines and no docstring or comment at its head. Say in one to four lines "
                        "which equation or FEClass::Method it computes, and the sign and configuration of what it writes."
                    )
        if bad:
            self.fail("\n" + "\n".join(bad))

    def test_citations_resolve(self):
        tool, known = citation_tool(), json.loads((ROOT / CITATIONS_FILE).read_text(encoding="utf-8"))
        self.assertEqual(
            known["pin"],
            tool.pins()[0],
            f"{CITATIONS_FILE} was written from another commit of FEBio; run tools/check_febio_citations.py",
        )
        names, ignored, files = set(known["names"]), set(known["not_febio"]), set(known["files"])
        bad = [
            f"{', '.join(places)}: {name} is not among the FEBio names at the pinned commit"
            for name, places in sorted(tool.citations().items())
            if name not in names and name.split("::")[0] not in ignored
        ]
        for path in sorted(PACKAGE.rglob("*.py")):
            for _, target in FEBIO_LINK.findall(path.read_text(encoding="utf-8")):
                if target.split("#")[0].rstrip(".,;") not in files:
                    bad.append(f"{rel(path)}: {target} is not among the FEBio files at the pinned commit")
        if bad:
            self.fail(
                "\n" + "\n".join(bad) + "\nRead the name in FEBio's source and correct it, or, for a new citation, "
                "run tools/check_febio_citations.py, which looks it up and writes the list."
            )

    def test_headers_name_a_source(self):
        known = json.loads((ROOT / CITATIONS_FILE).read_text(encoding="utf-8"))
        # Not the math types (vec3d, mat3d): code names them for Warp's as well.
        classes = {name.split("::")[0] for name in known["names"] if name[0].isupper()}
        grandfathered = set(self.b["headers_without_source"])
        bad = []
        for folder in MECHANICS:
            for path in sorted((PACKAGE / folder).rglob("*.py")):
                header = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
                entry = " ".join(COUNTERPART.findall(header))
                if (
                    FEBIO_CLASS_OR_FILE.search(header)
                    or classes & set(re.findall(r"\w+", header))
                    or re.search(r"^[:\s]*none\b|\bNone\b|(?i:\bnot in FEBio\b)", entry)
                    or path.relative_to(PACKAGE).as_posix() in grandfathered
                ):
                    continue
                bad.append(
                    f"{rel(path)}: the module header names no FEBio class, file or link. Name the source under "
                    '"FEBio counterpart", or write "None" there with what the module is instead.'
                )
        if bad:
            self.fail("\n" + "\n".join(bad))

    def test_contributing_unchanged(self):
        base, bodies = branch_base(self)
        if not git("diff", "--name-only", base, "--", "CONTRIBUTING.md"):
            return
        if re.search(r"^Contributing-change:", bodies, re.M):
            self.skipTest("a maintainer changed CONTRIBUTING.md with a Contributing-change: trailer")
        self.fail(
            "CONTRIBUTING.md is project policy and changes only with the maintainer's approval. Put operational "
            "detail in tests/README.md, docs/design/testing.md or docs/compatibility.md; a maintainer changes this "
            "file with a `Contributing-change:` trailer."
        )

    def test_limits_only_fall(self):
        base, bodies = branch_base(self)
        if re.search(r"^Budget-raise:", bodies, re.M):
            print(f"\n{BUDGET_FILE}: a commit since {base[:9]} carries a Budget-raise: trailer; limits not compared.")
            self.skipTest("a maintainer raised a limit with a Budget-raise: trailer")
        try:
            old = json.loads(git("show", f"{base}:{BUDGET_FILE}"))
        except subprocess.CalledProcessError:
            self.skipTest(f"the merge base {base[:9]} has no {BUDGET_FILE}")
        bad = []

        def compare(key, new, was, top=False):
            if isinstance(new, bool) or isinstance(new, str):
                return
            if isinstance(new, (int, float)):
                if isinstance(was, (int, float)) and new > was:
                    bad.append(key)
                return
            if isinstance(new, dict):
                for k, v in new.items():
                    if k in was:
                        compare(f"{key}.{k}" if key else k, v, was[k])
                    elif not top:
                        bad.append(f"{key}.{k}")
                for k in was:
                    if top and k not in new:
                        bad.append(k)
                return
            if isinstance(new, list):
                bad.extend(f"{key}.{v}" for v in new if v not in was)

        compare("", budget(), old, top=True)
        if bad:
            self.fail(
                "\n"
                + "\n".join(
                    f"limit {k} raised, or entry {k} added to a ratchet list. Cut the text instead; a maintainer "
                    "raises a limit with a `Budget-raise:` trailer in the commit."
                    for k in bad
                )
            )


if __name__ == "__main__":
    unittest.main()

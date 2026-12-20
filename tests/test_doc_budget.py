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

Plain Python, standard library only.
"""

import json
import re
import subprocess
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
HISTORY = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b"
    rf"|\b{MONTH}\s+\d{{1,2}},?\s+\d{{4}}\b"
    rf"|\b\d{{1,2}}\s+{MONTH}\s+\d{{4}}\b"
    rf"|\b{MONTH}\s+\d{{4}}\b"
    r"|\bPR\s*#\s*\d+|\bPRs?\s+\d+"
    r"|\bpull\s+requests?\s+#?\d+"
    r"|\bHandoffs?\s+[A-Z]{1,3}\d*\b"
    r"|\b(?:previously|formerly|originally|used to (?:be|have)|earlier version|before this change)\b"
    rf"|\bas of\s+(?:\d{{4}}-\d{{2}}-\d{{2}}|{MONTH}|v?\d+\.\d+|version\b|release\b|(?:FEBio|Warp|cuDSS)\s+v?\d)"
    r"|\bwas\s+(?:changed|removed|replaced|renamed)\b",
    re.I,
)
# Text a history pattern must not see: URLs, link targets, paths into findings/.
URL = re.compile(r"https?://\S+")
LINK_TARGET = re.compile(r"\]\([^)]*\)")
FINDINGS_PATH = re.compile(r"\S*findings/\S*")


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
        line = FINDINGS_PATH.sub(" ", LINK_TARGET.sub("]", URL.sub(" ", raw)))
        hits += [(n, m.group(0)) for m in HISTORY.finditer(line)]
    return hits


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
                n = row_words(LINK_TARGET.sub("]", line))
                if n > limit:
                    bad.append(f"findings/INDEX.md row '{line[:60]}...': {n} words, limit {limit}. Cut it to one line.")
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

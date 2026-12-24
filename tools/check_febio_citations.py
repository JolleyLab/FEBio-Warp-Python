# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Check the FEBio links and names cited in src/febio_warp against FEBio's source, and move the links.

The package cites FEBio in comments and docstrings: a link to a source file in
the module header, and `FEClass::Method` as text. This tool reads both, looks
them up in a clone of FEBio at the pinned commit (`DEVELOP=` in
tools/build_febio.sh), and writes what it finds to tests/febio_citations.json,
which tests/test_doc_budget.py reads. The test then needs no FEBio source.

FEBio's source, outside the repository (no build is needed):
    git init febio-src && cd febio-src
    git remote add origin https://github.com/febiosoftware/FEBio
    git fetch --depth 1 origin <hash of DEVELOP=> <hash of V4_13_0=>

Usage:
    uv run tools/check_febio_citations.py --source febio-src                # write the JSON; exit 1 if a citation fails
    uv run tools/check_febio_citations.py --source febio-src --to pin       # move the links to the pinned commit
    uv run tools/check_febio_citations.py --to develop                      # move the links to the develop branch
    uv run tools/check_febio_citations.py --file FECore/FESurface.cpp       # move the links to one file, once it is read

After `--to develop`, set `LINK_TARGET` in tests/test_doc_budget.py to "develop".

When the pin moves, fetch the old and the new commit. `--to pin` moves the
links to files whose source and header are the same at both commits, and prints
the others: those are the files to read again, each then moved with `--file`.
Only links that name a commit are compared: `--to pin` from `develop` moves
them all, so do not go through `develop` at a move of the pin.

A name resolves when a header declares the member in the class, a nested class,
a typedef, a namespace or a base class. The headers are read with patterns, not
with a C++ compiler: a name that resolves exists, which does not show that the
comment describes it correctly.
"""

from __future__ import annotations

import argparse
import ast
import io
import itertools
import json
import re
import subprocess
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "src" / "febio_warp"
CITATIONS = ROOT / "tests" / "febio_citations.json"
REPOSITORY = "https://github.com/febiosoftware/FEBio"

LINK = re.compile(
    re.escape(REPOSITORY) + r"/(?P<kind>blob|tree)/(?P<ref>[^/\s]+)/(?P<path>[\w./-]*\w)(?P<anchor>#\w+)?"
)
CITED = re.compile(
    r"(?<![\w:*>])(?P<scope>(?:[A-Za-z_]\w*(?:<\w*>)?::)*)(?P<sep>(?:(?<=::) ?)|::)(?P<member>~?[A-Za-z_]\w*)"
)
SENTENCE_END = re.compile(r"\.\s+(?=[A-Z`(])")
CLASS_NAME = re.compile(r"\b([A-Za-z_]\w*)::|\b(FE[A-Z0-9]\w*)")


def pins():
    """The hashes of `DEVELOP=` and `V4_13_0=` in tools/build_febio.sh."""
    text = (ROOT / "tools" / "build_febio.sh").read_text(encoding="utf-8")
    return tuple(re.search(rf"^{name}=([0-9a-f]{{40}})$", text, re.M).group(1) for name in ("DEVELOP", "V4_13_0"))


def comment_blocks(source):
    """(first line, text) of each run of whole-line comments, and of each trailing comment; "#" or "#:" removed."""
    blocks, last = [], None
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type != tokenize.COMMENT:
            continue
        line, column = token.start
        text = token.string.lstrip("#").removeprefix(":").strip()
        if last is not None and last == (line - 1, column):
            blocks[-1][1] += "\n" + text
        else:
            blocks.append([line, text])
        last = (line, column)
    return [tuple(block) for block in blocks]


def docstrings(tree):
    """(first line, text) of each docstring of a syntax tree."""
    kinds = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    return [
        (node.body[0].value.lineno, node.body[0].value.value)
        for node in ast.walk(tree)
        if isinstance(node, kinds) and ast.get_docstring(node, clean=False) is not None
    ]


def join_lines(text):
    """The text on one line; a "::" that opens a literal block (a blank line follows) is dropped."""
    return re.sub(r"\s+", " ", re.sub(r"::[ \t]*\n[ \t]*(?=\n)", " ", text))


def cited_names(text):
    """The `Name::member` citations of a comment or docstring.

    `::member` alone takes the class named before it in the same sentence. It
    is returned as "::member" when no class is named there.
    """
    text = join_lines(text)
    names = []
    for m in CITED.finditer(text):
        scope = re.sub(r"<\w*>", "", m["scope"])
        if not scope:
            sentence = SENTENCE_END.split(text[: m.start()])[-1]
            before = [a or b for a, b in CLASS_NAME.findall(sentence)]
            scope = f"{before[-1]}::" if before else "::"
        names.append(scope + m["member"])
    return names


def package_files():
    return sorted(PACKAGE.rglob("*.py"))


def citations():
    """{name: [file:line, ...]} of the package; the line is that of the comment's or docstring's start."""
    found = {}
    for path in package_files():
        source = path.read_text(encoding="utf-8")
        for line, text in comment_blocks(source) + docstrings(ast.parse(source)):
            for name in cited_names(text):
                found.setdefault(name, []).append(f"{path.relative_to(ROOT).as_posix()}:{line}")
    return found


# FEBio's source ------------------------------------------------------------


class Source:
    """A clone of FEBio, read by commit; the checked-out files are not used."""

    def __init__(self, directory):
        self.directory = directory
        self.trees = {}

    def git(self, *args, data=None):
        command = ["git", "-C", str(self.directory), *args]
        return subprocess.run(command, input=data, capture_output=True, check=True).stdout

    def tree(self, commit):
        """{path: object id} of a commit, folders included."""
        if commit not in self.trees:
            lines = self.git("ls-tree", "-r", "-t", commit).decode().splitlines()
            self.trees[commit] = {path: info.split()[2] for info, path in (line.split("\t", 1) for line in lines)}
        return self.trees[commit]

    def headers(self, commit):
        """The text of every header at a commit."""
        ids = [i for path, i in sorted(self.tree(commit).items()) if path.endswith((".h", ".hpp"))]
        out, texts, at = self.git("cat-file", "--batch", data="\n".join(ids).encode() + b"\n"), [], 0
        for _ in ids:
            end = out.index(b"\n", at)
            size = int(out[at:end].split()[2])
            texts.append(out[end + 1 : end + 1 + size].decode("utf-8", errors="replace"))
            at = end + 2 + size
        return texts

    def same(self, path, old, new):
        """Whether a file, and its header or source file, are the same at two commits."""
        stem = path.rsplit(".", 1)[0]
        a, b = self.tree(old), self.tree(new)
        return path in b and all(a.get(p) == b.get(p) for p in {path, stem + ".h", stem + ".cpp"})


SCOPE = re.compile(
    r"\b(?P<kind>class|struct|union|namespace|enum(?:\s+class)?)\s+(?:[A-Z0-9_]+_API\s+)?(?P<name>\w+)?"
    r"\s*(?:final\s*)?(?::(?!:)(?P<bases>[^{};()]*))?$"
)
DECLARED = re.compile(r"(~?\b[A-Za-z_]\w*)\s*(?=\(|;|,|\[|=|:(?!:)|$)")


def strip_cpp(text):
    """C++ without comments, preprocessor lines and the contents of strings."""
    text = re.sub(r"//[^\n]*|/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"^[ \t]*#(?:[^\n]*\\\n)*[^\n]*", " ", text, flags=re.M)
    return re.sub(r'"(?:\\.|[^"\\\n])*"', '""', text)


class Declarations:
    """What a set of C++ headers declares: members, base classes and typedefs, each by class name."""

    def __init__(self, headers):
        self.members, self.bases, self.aliases = {}, {}, {}
        for text in headers:
            self.read(strip_cpp(text))

    def read(self, text):
        """Walk the braces of a header; `stack` holds the open scopes, None for a function body."""
        stack, statement, depth = [], "", 0
        for piece in re.split(r"([{};()])", text):
            if piece == "(":
                depth += 1
                if depth == 1:
                    statement += "("
            elif piece == ")":
                depth = max(0, depth - 1)
                if depth == 0:
                    statement += ")"
            elif depth:
                continue
            elif piece == "{":
                stack.append(self.open(statement, stack))
                statement = ""
            elif piece == "}":
                if stack and stack[-1] is not None and stack[-1][1] == "enum":
                    self.declare(stack[-1], statement)
                if stack:
                    stack.pop()
                statement = ""
            elif piece == ";":
                if stack and stack[-1] is not None:
                    self.declare(stack[-1], statement)
                self.alias(statement, stack)
                statement = ""
            else:
                statement += piece

    def open(self, statement, stack):
        """The scope a brace opens: (names, kind), or None in a function body."""
        if stack and stack[-1] is None:
            return None
        statement = re.sub(r"template\s*<[^{}]*?>\s*(?=class|struct)", "", statement)
        m = SCOPE.search(statement)
        outer = stack[-1][0] if stack else ("",)
        if m is None:
            if stack:
                self.declare(stack[-1], statement)
            return None
        kind = m["kind"].split()[0]
        if kind == "enum":
            # The values of an enum belong to the scope around it as well.
            for o in outer:
                self.members.setdefault(o, set()).add(m["name"] or "")
            return (outer + ((m["name"],) if m["name"] else ()), "enum")
        name = m["name"] or ""
        for o in outer:
            self.members.setdefault(o, set()).add(name)
        self.members.setdefault(name, set())
        bases = re.sub(r"<[^<>]*>", "", m["bases"] or "")
        for base in bases.split(","):
            words = [w for w in re.findall(r"[\w:]+", base) if w not in ("public", "protected", "private", "virtual")]
            if words:
                self.bases.setdefault(name, set()).add(words[-1].split("::")[-1])
        return ((name,), "scope")

    def declare(self, scope, statement):
        statement = re.sub(r"\b(?:public|protected|private)\s*:", " ", statement)
        while re.search(r"<[^<>;]*>", statement):
            statement = re.sub(r"<[^<>;]*>", " ", statement)
        names = {m.group(1) for m in DECLARED.finditer(statement.strip())}
        if re.search(r"\boperator\b", statement):
            names.add("operator")
        for s in scope[0]:
            self.members.setdefault(s, set()).update(names)

    def alias(self, statement, stack):
        m = re.search(r"\btypedef\s+([\w:]+)(?:\s*<[^;]*>)?\s+(\w+)\s*$", statement)
        new, old = (m.group(2), m.group(1)) if m else (None, None)
        if m is None and (m := re.search(r"\busing\s+(\w+)\s*=\s*([\w:]+)", statement)):
            new, old = m.group(1), m.group(2)
        if new:
            self.aliases.setdefault(new, set()).add(old.split("::")[-1])

    def has(self, name, member, seen=()):
        """Whether `member` is declared in `name`, what it is a typedef of, or a base class."""
        if name in seen:
            return False
        if member in self.members.get(name, ()):
            return True
        related = self.bases.get(name, set()) | self.aliases.get(name, set())
        return any(self.has(r, member, (*seen, name)) for r in related)

    def resolves(self, citation):
        parts = citation.split("::")
        return bool(parts[0]) and all(self.has(a, b) for a, b in itertools.pairwise(parts))


# The two jobs ----------------------------------------------------------------


def write_citations(source):
    """Write tests/febio_citations.json; return the links and names that do not resolve."""
    pin, release = pins()
    ignored = json.loads(CITATIONS.read_text(encoding="utf-8"))["not_febio"] if CITATIONS.is_file() else []
    declared = Declarations(source.headers(pin))
    files, names, bad = set(), set(), []
    for path in package_files():
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for m in LINK.finditer(line):
                if m["path"] in source.tree(release if m["ref"] == release else pin):
                    files.add(m["path"])
                else:
                    bad.append(f"{path.relative_to(ROOT).as_posix()}:{n}: no file {m['path']} in FEBio")
    for name, places in sorted(citations().items()):
        if name.split("::")[0] in ignored:
            continue
        if declared.resolves(name):
            names.add(name)
        else:
            bad.append(f"{', '.join(places)}: {name} is not declared in FEBio's headers")
    content = {
        "_about": "Written by tools/check_febio_citations.py from FEBio's source at `pin`; do not edit `pin`, `files` "
        "or `names`. `not_febio` is kept by hand: classes and namespaces cited with :: that are not FEBio's.",
        "pin": pin,
        "not_febio": ignored,
        "files": sorted(files),
        "names": sorted(names),
    }
    CITATIONS.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8")
    return bad


def move_links(target, source=None, only=None):
    """Point the links at `target` ("pin" or "develop"); return (moved, {file: [place, ...]} left to read)."""
    pin, release = pins()
    new, moved, left = pin if target == "pin" else "develop", 0, {}
    for path in package_files():
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        place = ""

        def move(m):
            nonlocal moved
            old = m["ref"]
            if old in (new, release) or (only is not None and m["path"] != only):
                return m.group(0)
            hashed = re.fullmatch(r"[0-9a-f]{40}", old) is not None
            if only is None and target == "pin" and hashed:
                if source is None:
                    raise SystemExit("a move from one commit to another needs --source, with both commits fetched")
                if not source.same(m["path"], old, new):
                    left.setdefault(m["path"], []).append(place)
                    return m.group(0)
            moved += 1
            return m.group(0).replace(f"/{old}/", f"/{new}/", 1)

        for n, line in enumerate(lines):
            place = f"{path.relative_to(ROOT).as_posix()}:{n + 1}"
            lines[n] = LINK.sub(move, line)
        text = "".join(lines)
        if text != path.read_text(encoding="utf-8"):
            path.write_text(text, encoding="utf-8")
    return moved, left


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--source", metavar="DIR", help="a clone of FEBio that holds the pinned commit")
    p.add_argument("--to", choices=("pin", "develop"), help="move the links instead of writing the JSON")
    p.add_argument("--file", metavar="PATH", help="move the links to this FEBio file to the pin, changed or not")
    args = p.parse_args(argv)
    source = Source(args.source) if args.source else None
    if args.to or args.file:
        moved, left = move_links(args.to or "pin", source, args.file)
        print(f"{moved} links moved")
        for path, places in sorted(left.items()):
            print(f"changed between the two commits, read it again: {path} (cited at {', '.join(places)})")
        return 1 if left else 0
    if source is None:
        p.error("--source is needed to write tests/febio_citations.json")
    bad = write_citations(source)
    print("\n".join(bad) or "every link and name resolves")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

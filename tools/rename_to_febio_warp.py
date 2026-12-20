"""Rename the package to febio_warp, everywhere, in one pass.

The package was first named with the two words the other way round. This tool
makes the change in a checkout: the open repository, the private repository,
or any branch of either that was started before the rename and has to be
brought across it. It can be run again at any time; a checkout that is
already renamed is left as it is.

    python tools/rename_to_febio_warp.py check  [repo]   # report, change nothing
    python tools/rename_to_febio_warp.py apply  [repo]   # rename paths and text
    python tools/rename_to_febio_warp.py verify [repo]   # after apply: nothing left, everything compiles

What `apply` does, on files that git tracks:

1. Moves every path that carries the old name (`git mv`, so history follows).
2. Replaces the old name in the text of every file, in its four spellings:
   the package name, the upper-case prefix of the environment variables, the
   hyphenated distribution name, and the project's name in prose. Binary files are left alone.
3. Removes what the old directories leave behind (`__pycache__`, the old
   `*.egg-info`), because an old directory that still holds bytecode can be
   imported as a namespace package and hide a missed import.

It does not commit, and it does not touch environments: after it, run
`uv sync` and the tests. Untracked files are reported, not changed.

The rename also changed the pilot package, the environment variables of the
tests (now FEBIO_WARP_TEST_DEVICE, FEBIO_WARP_TEST_LEVEL, FEBIO_WARP_FBS_MODULE)
and the tag of the restart state file, so a state file written before it is
not read. To bring a branch started before the rename across it:

    git merge <the commit before the rename>    # the branch up to date with the old name
    python tools/rename_to_febio_warp.py apply  # take this file from main if the branch lacks it
    git commit -s -am "Rename the package in this branch"
    git merge -X ours <the rename commit>       # this branch already holds the rename and its own lines
    python tools/rename_to_febio_warp.py verify
    uv sync --extra dev

The old name is never written out in this file, so that the file itself
passes its own check.
"""

from __future__ import annotations

import argparse
import compileall
import re
import shutil
import subprocess
import sys
from pathlib import Path

A, B = "warp", "febio"
OLD, NEW = f"{A}_{B}", f"{B}_{A}"
# Order does not matter: no spelling is a substring of another.
SPELLINGS = [
    (OLD, NEW),  # package, and every name built on it (the pilot and private packages)
    (OLD.upper(), NEW.upper()),  # environment variables
    (f"{A}-{B}", f"{B}-{A}"),  # distribution name in lock files, console scripts
    (f"{A.title()} {B[:3].upper()}{B[3:]}", f"{B[:3].upper()}{B[3:]}-{A.title()}"),  # the project named in prose
]
# A spelling counts only at the start of a word, so that a longer word ending
# in the first half (PatchWarp, in a reference README) is left alone.
START = r"(?<![A-Za-z])"
REPLACE = [(re.compile(START + re.escape(old)), new) for old, new in SPELLINGS]
REPLACE_BYTES = [(re.compile((START + re.escape(old)).encode()), new.encode()) for old, new in SPELLINGS]
# Any spelling at all, to catch one that the list above does not cover.
ANY_OLD = re.compile(rf"{START}{A}[_\-. ]?{B}".encode(), re.IGNORECASE)
ANY_NEW = re.compile(rf"{B}[_\-]{A}".encode(), re.IGNORECASE)
# The repository is named FEBio-Warp, in prose and in URLs; that is not a hit.
PROSE = re.compile(rb"FEBio-Warp|FEBio Warp|FEBio/Warp")


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


def tracked(repo: Path) -> list[str]:
    return [p for p in git(repo, "ls-files", "-z").split("\0") if p]


def untracked(repo: Path) -> list[str]:
    return [p for p in git(repo, "ls-files", "-z", "-o", "--exclude-standard").split("\0") if p]


def read(path: Path) -> bytes | None:
    """The bytes of a text file; None for a link, a missing file or a binary file."""
    if path.is_symlink() or not path.is_file():
        return None
    data = path.read_bytes()
    return None if b"\0" in data else data


def old_hits(data: bytes) -> list[bytes]:
    return [m.group(0) for m in ANY_OLD.finditer(data)]


def replaced(text: str) -> str:
    for pattern, new in REPLACE:
        text = pattern.sub(new, text)
    return text


def survey(repo: Path) -> dict:
    """Where the old name is, and where the new name already is."""
    files = tracked(repo)
    report = {"paths": [], "text": {}, "new_already": {}, "untracked": {}}
    for name in files:
        if ANY_OLD.search(name.encode()):
            report["paths"].append(name)
        data = read(repo / name)
        if data is None:
            continue
        hits = old_hits(data)
        if hits:
            report["text"][name] = hits
        already = [m.group(0) for m in ANY_NEW.finditer(PROSE.sub(b"", data))]
        if already:
            report["new_already"][name] = already
    for name in untracked(repo):
        data = read(repo / name)
        if ANY_OLD.search(name.encode()) or (data is not None and old_hits(data)):
            report["untracked"][name] = True
    return report


def show(report: dict, verbose: bool) -> None:
    spellings: dict[bytes, int] = {}
    for hits in report["text"].values():
        for h in hits:
            spellings[h] = spellings.get(h, 0) + 1
    total = sum(spellings.values())
    print(f"old name in text:   {total} in {len(report['text'])} tracked files")
    for s, n in sorted(spellings.items(), key=lambda kv: -kv[1]):
        known = any(s.decode() == old for old, _ in SPELLINGS)
        print(f"    {n:5d}  {s.decode()}{'' if known else '   <- spelling the tool does not replace'}")
    print(f"old name in paths:  {len(report['paths'])} tracked paths")
    print(f"untracked files with the old name (not changed by apply): {len(report['untracked'])}")
    if verbose:
        for name in sorted(report["text"]):
            print(f"    text  {name}")
        for name in sorted(report["paths"]):
            print(f"    path  {name}")
    for name in sorted(report["untracked"])[: None if verbose else 10]:
        print(f"    untracked  {name}")


def move_paths(repo: Path) -> list[tuple[str, str]]:
    """Move the shallowest path component that carries the old name, until none does."""
    moves = []
    while True:
        target = None
        for name in tracked(repo):
            parts = name.split("/")
            for i, part in enumerate(parts):
                if replaced(part) != part:
                    target = "/".join(parts[: i + 1])
                    break
            if target:
                break
        if target is None:
            return moves
        head, _, tail = target.rpartition("/")
        new = (head + "/" if head else "") + replaced(tail)
        if (repo / new).exists():
            sys.exit(f"cannot move {target}: {new} already exists. Nothing further was changed; look at both.")
        git(repo, "mv", target, new)
        moves.append((target, new))


def clean_leftovers(repo: Path, moves: list[tuple[str, str]]) -> list[str]:
    """Remove bytecode and package metadata left under the old names. Returns what could not be removed."""
    stuck = []
    for old, _ in moves:
        path = repo / old
        if not path.is_dir():
            continue
        for cache in list(path.rglob("__pycache__")):
            shutil.rmtree(cache)
        for sub in sorted((p for p in path.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
            if not any(sub.iterdir()):
                sub.rmdir()
        if any(path.iterdir()):
            stuck.append(old)
        else:
            path.rmdir()
    for info in repo.glob("**/*.egg-info"):
        if ".venv" in info.parts or "node_modules" in info.parts:
            continue
        if replaced(info.name) != info.name:
            shutil.rmtree(info)
    return stuck


def apply(repo: Path, allow_dirty: bool) -> int:
    if not allow_dirty and git(repo, "status", "--porcelain", "--untracked-files=no").strip():
        sys.exit("the checkout has uncommitted changes to tracked files; commit or stash them first (or --allow-dirty)")
    before = survey(repo)
    unknown = sorted(
        {h.decode() for hits in before["text"].values() for h in hits if replaced(h.decode()) == h.decode()}
    )
    if unknown:
        sys.exit(f"spellings this tool does not replace: {unknown}. Add them to SPELLINGS or fix them by hand first.")
    moves = move_paths(repo)
    changed = 0
    for name in tracked(repo):
        path = repo / name
        data = read(path)
        if data is None:
            continue
        new = data
        for pattern, repl in REPLACE_BYTES:
            new = pattern.sub(repl, new)
        if new != data:
            path.write_bytes(new)
            changed += 1
    stuck = clean_leftovers(repo, moves)
    print(f"moved {len(moves)} paths:")
    for old, new in moves:
        print(f"    {old} -> {new}")
    print(f"rewrote {changed} files")
    if before["new_already"]:
        print("the new name was already in these files before the rename (look at each once):")
        for name, hits in sorted(before["new_already"].items()):
            print(f"    {replaced(name)}  ({len(hits)})")
    for old in stuck:
        print(f"LEFT BEHIND: {old} still holds files git does not track; move or delete them by hand")
    print("next: uv sync, then `verify`, pre-commit and the tests. Nothing was committed.")
    return 1 if stuck else 0


def verify(repo: Path) -> int:
    report = survey(repo)
    bad = 0
    if report["text"] or report["paths"]:
        show(report, verbose=True)
        bad += 1
    else:
        print("old name: none in tracked files or paths")
    if report["untracked"]:
        print(f"untracked files that still carry the old name ({len(report['untracked'])}):")
        for name in sorted(report["untracked"]):
            print(f"    {name}")
    # A directory under the old name, tracked or not, can still be imported.
    stale = [
        p
        for p in repo.rglob("*")
        if p.is_dir() and ANY_OLD.search(p.name.encode()) and ".venv" not in p.parts and ".git" not in p.parts
    ]
    for p in stale:
        print(f"STALE DIRECTORY: {p.relative_to(repo)}")
    bad += bool(stale)
    sources = [repo / n for n in tracked(repo) if n.endswith(".py")]
    failed = [str(p.relative_to(repo)) for p in sources if not compileall.compile_file(str(p), quiet=2, legacy=False)]
    for name in failed:
        print(f"DOES NOT COMPILE: {name}")
    bad += bool(failed)
    print(f"compiled {len(sources) - len(failed)} of {len(sources)} Python files")
    print("verify: " + ("FAILED" if bad else "ok"))
    return 1 if bad else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["check", "apply", "verify"])
    parser.add_argument("repo", nargs="?", default=".")
    parser.add_argument("--allow-dirty", action="store_true", help="apply on top of uncommitted changes")
    parser.add_argument("-v", "--verbose", action="store_true", help="list every file")
    args = parser.parse_args()
    repo = Path(git(Path(args.repo).resolve(), "rev-parse", "--show-toplevel").strip())
    if args.command == "check":
        report = survey(repo)
        show(report, args.verbose)
        return 1 if report["text"] or report["paths"] else 0
    if args.command == "apply":
        return apply(repo, args.allow_dirty)
    return verify(repo)


if __name__ == "__main__":
    sys.exit(main())

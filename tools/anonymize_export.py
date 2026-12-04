"""Copy the tracked files into an anonymized folder outside the repo.

    python tools/anonymize_export.py /path/outside/repo/export

It skips private files and this script, then replaces names, emails, paths
and course references. It fails if grep still finds an identifying string.
Nothing is uploaded. See writeup/jolie/REPORT.md for the anonymous-mirror steps.
"""

import argparse
import fnmatch
import re
import shutil
import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parent.parent
EXCLUDE = (
    "writeup/*/REPORT.md", "writeup/*/admin_checklist.md", "instructions.txt", "paper.txt",
    "*/instructions.txt", "*/paper.txt", "tools/anonymize_export.py",
)
NOTE_NAME = re.compile(r"(^|/)(notes?|personal)([_./-]|$)|(^|[_-])notes?\.(md|txt)$", re.IGNORECASE)

# (pattern, replacement), applied in order. Longer names come before first names.
REPLACEMENTS = [
    (r"https?://github\.com/[\w.-]+/[\w.-]+", "https://anonymous.example/repository"),
    (r"[\w.+-]+@[\w-]+(\.[\w-]+)+", "anonymous@example.com"),
    (r"/Users/[^/\s\"']+", "/home/anonymous"),
    (r"/home/(?!anonymous)[^/\s\"']+", "/home/anonymous"),
    (r"\bJuli Huang\b", "Author A"),
    (r"\bJolie Li\b", "Author B"),
    (r"\bSummer Li\b", "Author C"),
    (r"\bJuli\b", "Author A"),
    (r"\bJolie\b", "Author B"),
    (r"\bSummer\b", "Author C"),
    # Lowercase forms, e.g. the writeup/<name>/ folders. Paths are scrubbed too,
    # so \input{../writeup/juli/...} still points at the renamed folder.
    (r"\bjuli\b", "author-a"),
    (r"\bjolie\b", "author-b"),
    (r"\bsummer\b", "author-c"),
    (r"\b(summerrlli|jolieznli|TheClassicTechno|jolieli|julih|summerli)\b", "anonymous"),
    (r"(?i)stanford( university)?", "our institution"),
    (r"(?i)\bcs[ -]?238\b", "the course"),
    (r"(?i)cs238", "course"),
    (r"(?i)\baa[ -]?228\b", "the course"),
    (r"(?i)aa228", "course"),
]
# Every string that must not appear anywhere in the export (case-insensitive).
FORBIDDEN = [
    "Juli Huang", "Jolie Li", "Summer Li", "Juli", "Jolie", "Summer",
    "summerrlli", "jolieznli", "TheClassicTechno", "jolieli", "julih", "summerli",
    "Stanford", "CS238", "CS 238", "AA228", "AA 228", "@stanford.edu",
]


def tracked_files():
    out = subprocess.run(["git", "ls-files", "-z"], cwd=REPO, check=True, capture_output=True).stdout
    return [p for p in out.decode().split("\0") if p]


def excluded(path):
    return (path.startswith(".git/") or any(fnmatch.fnmatch(path, pattern) for pattern in EXCLUDE)
            or NOTE_NAME.search(path) is not None)


def scrub(text):
    for pattern, replacement in REPLACEMENTS:
        text = re.sub(pattern, replacement, text)
    return text


def leftovers(out):
    """grep the export for each forbidden string; return the matching lines."""
    found = []
    for needle in FORBIDDEN:
        # Short first names only as whole words, so e.g. "Julia" is not a match.
        pattern = rf"\b{re.escape(needle)}\b" if needle.isalpha() and len(needle) <= 6 else re.escape(needle)
        result = subprocess.run(["grep", "-rainE", pattern, str(out)],
                                capture_output=True, text=True, errors="replace")
        if result.returncode == 0:
            found += [f"[{needle}] {line[:200]}" for line in result.stdout.splitlines()]
        elif result.returncode > 1:
            raise RuntimeError(f"grep failed: {result.stderr}")
    for path in out.rglob("*"):  # file and folder names
        rel = str(path.relative_to(out))
        found += [f"[{needle}] path: {rel}" for needle in FORBIDDEN
                  if re.search(rf"\b{re.escape(needle)}\b" if needle.isalpha() and len(needle) <= 6
                               else re.escape(needle), rel, re.IGNORECASE)]
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="Empty or new folder outside the repository.")
    out = parser.parse_args().out.resolve()
    if out == REPO or REPO in out.parents:
        sys.exit(f"Refusing to export inside the repository: {out}")
    if out.exists() and any(out.iterdir()):
        sys.exit(f"Output folder is not empty: {out}")

    copied, skipped, scrubbed = 0, [], 0
    for rel in tracked_files():
        if excluded(rel):
            skipped.append(rel)
            continue
        src, dst = REPO / rel, out / scrub(rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        data = src.read_bytes()
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            shutil.copyfile(src, dst)  # binary files are copied as is but still checked
        else:
            clean = scrub(text)
            scrubbed += clean != text
            dst.write_text(clean, encoding="utf-8")
        shutil.copymode(src, dst)
        copied += 1

    print(f"Copied {copied} files to {out} ({scrubbed} text files changed); skipped {len(skipped)}:")
    for rel in skipped:
        print(f"  - {rel}")
    found = leftovers(out)
    if found:
        print(f"FAILED: {len(found)} identifying matches remain:", file=sys.stderr)
        for line in found[:50]:
            print(f"  {line}", file=sys.stderr)
        sys.exit(1)
    print(f"Checked {len(FORBIDDEN)} identifying strings with grep: none found.")


if __name__ == "__main__":
    main()

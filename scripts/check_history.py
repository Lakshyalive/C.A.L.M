"""Inspect every reachable tree, including paths reused for identical blobs."""
import re
import subprocess
import sys

FORBIDDEN = re.compile(
    rb"(^|/)(books|media|rag images|therapy_db|data|__pycache__)/"
    rb"|\.(pdf|wav|mp4|py[co]|sqlite3?|db|pickle|pkl|bin|hnsw|npy|npz)(-wal|-shm)?$",
    re.I,
)


def git(*args):
    return subprocess.check_output(["git", *args])


if __name__ == "__main__":
    if git("rev-parse", "--is-shallow-repository").strip() != b"false":
        sys.exit("Full history required")
    commits = git("rev-list", "--all", "HEAD").splitlines()
    problems = set()
    for commit in commits:
        for path in git("ls-tree", "-rz", "--name-only", commit.decode()).split(b"\0"):
            if FORBIDDEN.search(path):
                problems.add(path)
    if problems:
        for path in sorted(problems):
            print(f"Generated or private artifact: {path!r}", file=sys.stderr)
        sys.exit(1)
    print(f"Checked {len(commits)} reachable commits")

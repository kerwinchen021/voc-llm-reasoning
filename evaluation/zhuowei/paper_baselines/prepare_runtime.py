"""Rebuild the exact local Git checkout recorded in the MATH-500 policy identifiers."""

import os
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[3]
INTEGRATION = "585a68e3b387f8cc9bd31d000ede63f7e97a235f"
FROZEN = "1e352c568cc75c7ec4eb20f52ecdbc28ccf955db"


def git(repo, *args, **kwargs):
    return subprocess.check_output(["git", "-C", str(repo), *args], **kwargs)


def snapshot(repo, message, timestamp, *, parent=None):
    tree = git(repo, "write-tree").decode().strip()
    person = "Local evaluation <evaluation@localhost>"
    headers = [f"tree {tree}"]
    if parent:
        headers.append(f"parent {parent}")
    headers.extend([f"author {person} {timestamp} -0500", f"committer {person} {timestamp} -0500"])
    obj = "\n".join([*headers, "", message, ""]).encode()
    return git(repo, "hash-object", "-t", "commit", "-w", "--stdin", input=obj).decode().strip()


def build(source, revision, destination, file_list, patch):
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        repo = Path(work) / "runtime"
        repo.mkdir()
        git(repo, "init", "-q", "--object-format=sha1")
        for rel in file_list.read_text().splitlines():
            target = repo / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(git(source, "show", f"{revision}:{rel}"))
        git(repo, "-c", "core.autocrlf=false", "add", "-f", ".")
        base = snapshot(repo, f"Verified runtime files from {INTEGRATION}", 1796329040)
        git(repo, "apply", "--index", str(patch))
        head = snapshot(repo, "Add preregistered trailing-token confidence baseline", 1796329045, parent=base)
        if head != FROZEN:
            raise RuntimeError(f"Reconstructed runtime {head} differs from the frozen evaluation {FROZEN}")
        git(repo, "update-ref", "HEAD", head)
        os.rename(repo, destination)


def main():
    destination = ROOT / ".cache" / "v68-eval-src-585a68e"
    if destination.exists():
        if git(destination, "rev-parse", "HEAD").decode().strip() != FROZEN:
            raise RuntimeError(f"A different checkout already exists at {destination}")
        git(destination, "diff", "--quiet", "HEAD", "--")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", f"{INTEGRATION}^{{commit}}"],
                          stderr=subprocess.DEVNULL).returncode:
            git(ROOT, "fetch", "--no-tags", "origin", INTEGRATION)
        build(ROOT, INTEGRATION, destination, Path(__file__).with_name("runtime-files.txt"),
              ROOT / "results/v68-math500-20261203/confidence-v68.patch")
    print(f"Verified frozen runtime {FROZEN} at {destination}")


if __name__ == "__main__":
    main()

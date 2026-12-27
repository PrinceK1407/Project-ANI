"""Write a SHA-256 manifest (path,sha256) of every file under a folder.

Standard library only, so whoever holds the training data can run it without the ANI stack:
    python make_manifest.py <train_folder> train_manifest.csv
Paths are relative to <train_folder> and use forward slashes. Used by ANI-25 for the leak check.
"""
import csv
import hashlib
import os
import sys


def sha256_of(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("usage: python make_manifest.py <folder> <manifest.csv>")
    root, out_path = sys.argv[1], sys.argv[2]
    rows = []
    for directory, _, files in os.walk(root):
        for name in files:
            full = os.path.join(directory, name)
            rows.append((os.path.relpath(full, root).replace(os.sep, "/"), sha256_of(full)))
    rows.sort()  # same input -> identical file
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "sha256"])
        writer.writerows(rows)
    print(f"{len(rows)} files -> {out_path}")


if __name__ == "__main__":
    main()

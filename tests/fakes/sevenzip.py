"""A fake `7z`, run through a wrapper script placed first on PATH.

Usage (by the wrapper): `python sevenzip.py <log> x -y -o<dir> <archive>`. The test
"7z" archives are zip files, so this extracts them with `zipfile`, the way 7-Zip
would lay them out, and appends each call's arguments to `<log>`.
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path


def main(argv: list[str]) -> int:
    log, args = Path(argv[0]), argv[1:]
    with log.open("a") as f:
        f.write(json.dumps(args) + "\n")
    if not args or args[0] != "x":
        print("fake 7z supports only: x -y -o<dir> <archive>", file=sys.stderr)
        return 7
    out = next((a[2:] for a in args if a.startswith("-o")), ".")
    archive = [a for a in args[1:] if not a.startswith("-")][-1]
    try:
        with zipfile.ZipFile(archive) as z:
            z.extractall(out)
    except (OSError, zipfile.BadZipFile) as error:
        print(f"ERROR: {archive}: {error}", file=sys.stderr)
        return 2
    print("Everything is Ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

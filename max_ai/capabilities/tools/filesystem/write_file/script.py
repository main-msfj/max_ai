"""Runs inside the sandbox: writes one file for write_file. Standard library only."""

import hashlib
import json
import os
import shutil
import sys
from typing import Any


def inside(file: str, folders: list[str]) -> bool:
    """``file`` (links resolved) is in one of ``folders``."""
    return any(file.startswith(os.path.realpath(folder) + os.sep) for folder in folders)


def write(request: dict[str, Any], content: bytes) -> dict[str, bool]:
    # 1. All of the content arrived.
    if hashlib.sha256(content).hexdigest() != request["sha256"]:
        raise ValueError("its content arrived incomplete")

    # 2. Resolve the path from the working directory, links included.
    cwd: str = request["cwd"]
    given: str = request["path"]
    file = os.path.realpath(os.path.join(cwd, given))
    if not inside(file, request["allowed"]):
        folders = ", ".join(request["allowed"])
        raise ValueError(
            f"it resolves to {file}, which is outside the folders you can write "
            f"({folders}); use a full path inside one of them"
        )
    if os.path.isdir(file):
        raise ValueError("it is a folder, not a file")
    # 3. An existing file is replaced only if the model saw it as it is now;
    #    the harness, which has no eyes, says it replaces.
    existed = os.path.exists(file)
    if existed and not request.get("replace"):
        with open(file, "rb") as handle:
            now = hashlib.sha256(handle.read()).hexdigest()
        if request["seen"] is None:
            raise ValueError("it already exists and you have not read it; read it first")
        if request["seen"] != now:
            raise ValueError("it changed since you read it; read it again")

    # 5. Write beside the file and swap, so a cut write leaves no half file.
    os.makedirs(os.path.dirname(file), exist_ok=True)
    partial = file + ".partial"
    with open(partial, "wb") as handle:
        handle.write(content)
    if existed:
        shutil.copymode(file, partial)  # a script stays executable
    os.replace(partial, file)
    return {"existed": existed}


def main() -> None:
    try:
        answer: dict[str, Any] = {"ok": True, **write(json.loads(sys.argv[1]), sys.stdin.buffer.read())}
    except (ValueError, OSError) as error:
        answer = {"ok": False, "error": str(error)}
    print(json.dumps(answer))


if __name__ == "__main__":
    main()

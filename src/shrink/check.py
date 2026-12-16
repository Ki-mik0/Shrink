"""``shrink apply --check CMD``: run the project's tests on the merged answer first.

The merged files are put in place, ``CMD`` runs in the repository (so its virtual
environment, editable installs and relative paths work as usual), and if it fails
every file is put back as it was: new files are removed, changed ones restored.
The restore runs in ``finally``, so a failing command, an exception or Ctrl+C all
leave the repository as they found it.

On failure the caller prints a request for the model to fix its answer, with the
end of the command's output.
"""

from __future__ import annotations

import contextlib
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

TIMEOUT = 900  # seconds
TAIL_LINES = 60


@dataclass(frozen=True)
class CheckResult:
    passed: bool
    output: str  # the end of what the command printed


def _tail(text: str, lines: int = TAIL_LINES) -> str:
    kept = text.rstrip().splitlines()[-lines:]
    return "\n".join(kept)


def run_with_changes(
    root: Path, changes: Sequence[tuple[Path, bytes]], command: str, timeout: int = TIMEOUT
) -> CheckResult:
    """Write ``changes``, run ``command`` in ``root``, and put every file back."""
    saved = [(target, target.read_bytes() if target.is_file() else None) for target, _ in changes]
    created_dirs: list[Path] = []
    try:
        for target, data in changes:
            missing = [p for p in reversed(target.parents) if not p.exists()]
            created_dirs.extend(missing)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        try:
            done = subprocess.run(  # the user's own test command
                command,
                shell=True,
                cwd=root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            output = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            return CheckResult(False, _tail(output + f"\n(timed out after {timeout} s)"))
        output = (done.stdout or "") + (done.stderr or "")
        return CheckResult(done.returncode == 0, _tail(output))
    finally:
        for target, original in saved:
            if original is None:
                target.unlink(missing_ok=True)
            else:
                target.write_bytes(original)
        for folder in reversed(created_dirs):
            with contextlib.suppress(OSError):
                folder.rmdir()  # only if still empty


def fix_request(command: str, output: str) -> str:
    """What to send back to the model when its answer fails the tests."""
    fence = "`" * 3
    return (
        "The code in your answer fails the project's tests, so it was not applied. "
        "Fix it.\n\n"
        f"Command: {command}\n\n"
        f"Output (last {TAIL_LINES} lines):\n{fence}\n{output}\n{fence}\n\n"
        "Answer in the same format as before ('## File:' or '## Patch:' sections), "
        "with only the files that need to change.\n"
    )

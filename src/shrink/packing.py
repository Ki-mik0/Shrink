"""The files of a project as one packed context: ``shrink pack`` and ``shrink mcp``.

Files are listed by git, so ``.gitignore`` is honoured; without git the usual
dependency and build folders are skipped. Secrets (by name, or a private key or
access token inside), binary files, lock files and very large files are left
out: what is packed goes to a model.
"""

from __future__ import annotations

import io
import os
import re
import subprocess
import sys
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import click

from shrink import messages
from shrink.programs import find_program

MAX_FILE_BYTES = 512 * 1024

_SKIPPED_FOLDERS = frozenset(
    {
        ".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build", "target",
        ".mypy_cache", ".pytest_cache", ".ruff_cache", ".hypothesis", ".idea",
    }
)  # fmt: skip
_LOCK_FILES = frozenset(
    {
        "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "uv.lock", "poetry.lock",
        "cargo.lock", "gemfile.lock", "composer.lock", "pipfile.lock", ".coverage",
    }
)  # fmt: skip
_SECRET_NAME = re.compile(
    r"\.env([._-].*)?|\.envrc|.*\.env|\.npmrc|\.pypirc|\.netrc|\.htpasswd|\.git-credentials"
    r"|id_(rsa|dsa|ecdsa|ed25519)(\..*)?|credentials(\.(json|ya?ml|toml|ini))?"
    r"|secrets?\.(json|ya?ml|toml|ini)|.*service[-_ ]?account.*\.json"
    r"|kubeconfig|\.pgpass|\.dockercfg|.*\.tfvars(\.json)?|.*\.tfstate(\..*)?"
    r"|.*\.(pem|key|pfx|p12|keystore|jks|ppk)",
    re.I,
)
_TEMPLATES = (".example", ".sample", ".template", ".dist", ".pub")
SECRET_TEXT = re.compile(
    # a key in a JSON file has its line breaks written as \n
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----(?:\\[rn]|\s)*[A-Za-z0-9+/=]{32}"
    r"|-----BEGIN PGP PRIVATE KEY BLOCK-----"
    r"(?:\\[rn]|\s|[A-Za-z][\w-]*:[^\n\\]*)*[A-Za-z0-9+/=]{32}"
    r"|PuTTY-User-Key-File-\d:"
    r"|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"
    r"|\bnpm_[A-Za-z0-9]{36}\b"
    r"|\bpypi-AgE[A-Za-z0-9_-]{50,}"
    r"|\bhf_[A-Za-z0-9]{30,}\b"
    r"|\bgh[pousr]_[A-Za-z0-9]{36}\b"
    r"|\bgithub_pat_[A-Za-z0-9_]{40,}"
    r"|\bglpat-[A-Za-z0-9_-]{20,}"
    r"|\bsk-[A-Za-z0-9_-]{32,}"
    r"|\b[rs]k_live_[A-Za-z0-9]{16,}"
    r"|\bAIza[0-9A-Za-z_-]{35}"
    r"|\bxox[baprs]-[0-9]{6,}-[A-Za-z0-9-]{16,}"
    # a password inside a URL, but not a placeholder or one for this machine
    r"|://[^/\s:@'\"{}$<>]*:(?!(?:password|passwd|secret|changeme|yourpassword)@|[${<%*])"
    r"[^/\s:@'\"]{6,}@(?!localhost|127\.0\.0\.1|\[::1\]|example\.)"
)
_PEM_BLOCK = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----.*?"
    r"(?:-----END [A-Z ]*PRIVATE KEY(?: BLOCK)?-----|\Z)",
    re.S,
)


def redacted(text: str) -> str:
    """Test output goes to a model: keys a test printed do not."""
    return SECRET_TEXT.sub("[redacted]", _PEM_BLOCK.sub("[redacted]", text))


@dataclass
class Project:
    files: list[tuple[str, str]] = field(default_factory=list)  # (path, LF text)
    skipped: list[str] = field(default_factory=list)  # "path (why)"


def is_secret_name(path: str) -> bool:
    name = path.replace("\\", "/").rsplit("/", 1)[-1].rstrip(". ")
    return not name.lower().endswith(_TEMPLATES) and _SECRET_NAME.fullmatch(name) is not None


def collect(
    root: Path,
    paths: Sequence[Path] = (),
    exclude: Iterable[Path] = (),
    *,
    listed_only: bool = False,
) -> Project:
    """The text files of ``paths`` (default: all of ``root``), named relative to
    ``root``. A file named outright is read even if git ignores it (not with
    ``listed_only``), but secrets never are. Raises ``ValueError`` for a path outside
    ``root``."""
    base = root.resolve()
    named: list[str] = []
    folders: list[str] = []
    for path in paths or (base,):
        if _is_network(str(path)) and not _is_network(str(base)):
            raise ValueError(f"{path}: a network path")  # not even looked up
        full = (path if path.is_absolute() else base / path).resolve()
        if not full.is_relative_to(base):
            raise ValueError(f"{path}: outside the project folder {base}")
        if not full.exists():
            raise ValueError(f"{path}: no such file or folder")
        relative = full.relative_to(base).as_posix()
        (named if full.is_file() and not listed_only else folders).append(relative)
    listed = _listed(base, ["."] if listed_only else folders) if folders else []
    if listed_only and "." not in folders:
        listed = [name for name in listed if any(f"{name}/".startswith(f"{f}/") for f in folders)]
    skip = {path.resolve() for path in exclude}
    project = Project()
    for relative in sorted({*listed, *named}):
        full = base / relative
        resolved = full.resolve()
        inside = resolved.relative_to(base).parts if resolved.is_relative_to(base) else ()
        if resolved in skip or ".git" in (p.lower() for p in (*relative.split("/"), *inside)):
            continue
        why = _why_not(base, full, relative, explicit=relative in named)
        if why == "":
            continue  # listed by git but deleted, or a folder (a submodule)
        if why is None:
            raw = full.read_bytes()
            why = why_not_content(raw)
            if why is None:
                text = raw.decode("utf-8-sig").replace("\r\n", "\n")
                project.files.append((relative, text))
                continue
        project.skipped.append(f"{relative} ({why})")
    return project


def _why_not(base: Path, full: Path, relative: str, *, explicit: bool) -> str | None:
    """Why a file is left out, judged by its name and size; ``""``: not a file."""
    if not full.is_file():
        return ""
    if not full.resolve().is_relative_to(base):
        return "a link out of the project"
    if is_secret_name(relative) or is_secret_name(full.resolve().name):
        return "may hold secrets"
    if not explicit and full.name.lower() in _LOCK_FILES:
        return "lock file"
    if full.stat().st_size > MAX_FILE_BYTES:
        return f"over {MAX_FILE_BYTES // 1024} KB"
    return None


def _is_network(path: str) -> bool:
    return path.replace("\\", "/").startswith("//")


def why_not_content(raw: bytes) -> str | None:
    if b"\0" in raw:
        return "binary"
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return "not UTF-8 text"
    return "holds a key or token" if SECRET_TEXT.search(text) else None


def _listed(base: Path, folders: list[str]) -> list[str]:
    """The files under ``folders``: what git would see, else a walk."""
    git = find_program("git")  # never a git.exe that the project brings along
    done = None
    if git is not None:
        command = [git, "-c", "core.fsmonitor=false", "ls-files", "-z"]
        command += ["--cached", "--others", "--exclude-standard", "--", *folders]
        try:
            done = subprocess.run(
                command, cwd=base, capture_output=True, stdin=subprocess.DEVNULL, check=False
            )
        except OSError:
            done = None
    if done is not None and done.returncode == 0:
        return [name for name in done.stdout.decode("utf-8", "replace").split("\0") if name]
    if any((folder / ".git").exists() for folder in (base, *base.parents)):
        # walking instead would send what .gitignore keeps out
        why = "git is not on PATH" if done is None else done.stderr.decode("utf-8", "replace")
        raise ValueError(f"cannot list the files of this git repository: {why.strip()}")
    messages.warn("pack: not a git repository, so .gitignore is not read")
    return [name for folder in folders for name in _walk(base, base / folder)]


def _walk(base: Path, folder: Path) -> Iterator[str]:
    for current, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d not in _SKIPPED_FOLDERS and not d.startswith("."))
        for name in files:
            yield (Path(current) / name).relative_to(base).as_posix()


# ------------------------------------------------------------------ framing


def _files_to_prompt(files: Sequence[tuple[str, str]]) -> str:
    return "".join(f"{path}\n---\n{text.rstrip()}\n---\n" for path, text in files)


def _cxml(files: Sequence[tuple[str, str]]) -> str:
    documents = "".join(
        f'<document index="{number}">\n<source>{path}</source>\n<document_content>\n'
        f"{text.rstrip()}\n</document_content>\n</document>\n"
        for number, (path, text) in enumerate(files, 1)
    )
    return f"<documents>\n{documents}</documents>\n"


def _repomix_xml(files: Sequence[tuple[str, str]]) -> str:
    parts = "".join(f'<file path="{path}">\n{text.rstrip()}\n</file>\n\n' for path, text in files)
    return f"<files>\n{parts}</files>\n"


_FRAMES = (("files-to-prompt", _files_to_prompt), ("cxml", _cxml), ("repomix-xml", _repomix_xml))


def pack_text(files: Sequence[tuple[str, str]]) -> tuple[str, str]:
    """The files as one stream and the name of its format: files-to-prompt, unless
    a file holds lines that would be taken for separators."""
    from shrink.apply import context_files  # how ``shrink apply --context`` reads it

    wanted = {path: text.rstrip() for path, text in files}
    for name, render in _FRAMES:
        text = render(files)
        try:
            read = context_files(text)
        except ValueError:  # one file's lines imitate another's header
            continue
        if {path: found.rstrip() for path, found in read.items()} == wanted:
            return text, name
    raise ValueError("cannot pack these files: every format's separators occur inside them")


# ------------------------------------------------------------------ shrink pack


def _command() -> click.Command:
    """``shrink pack``: the filter's own options, over files instead of stdin."""
    from shrink.cli import cli

    own: list[click.Parameter] = [
        click.Argument(["paths"], nargs=-1, type=click.Path(path_type=Path)),
        click.Option(
            ["--root"],
            type=click.Path(file_okay=False, exists=True, path_type=Path),
            default=Path("."),
            help="Project folder; file names are given relative to it.",
        ),
        click.Option(
            ["-o", "--output"],
            type=click.Path(dir_okay=False, path_type=Path),
            help="Write to FILE as UTF-8 instead of stdout (Windows PowerShell's > does not).",
        ),
    ]
    shared = [p for p in cli.params if p.name not in ("fmt", "delimiter", "download")]
    return click.Command(
        "pack",
        params=[*own, *shared],
        callback=_pack,
        context_settings={"help_option_names": ["-h", "--help"]},
        help="Collect the files of a project (default: all of --root) and compress them "
        "into one context for a model.\n\n"
        'Example: shrink pack --edit "add a /todos endpoint" -o context.txt',
    )


def _pack(paths: tuple[Path, ...], root: Path, output: Path | None, **options: object) -> None:
    from shrink.cli import cli

    try:
        # relative paths are meant from the current folder, as for any command
        given = tuple(path.resolve() for path in paths)
        if output is not None and output.is_symlink():
            # a project may commit a link to a file of the user's under the usual name
            raise ValueError(f"{output}: a link; give the file it points to, or another name")
        project = collect(root, given, exclude=() if output is None else (output,))
        text, fmt = pack_text(project.files)
    except (ValueError, OSError) as exc:
        raise click.UsageError(str(exc)) from None
    if not project.files:
        raise click.UsageError("no text files to pack")
    left_out = f"; left out: {', '.join(project.skipped)}" if project.skipped else ""
    messages.info(f"pack: {len(project.files)} file(s){left_out}")
    stdin, stdout = sys.stdin, sys.stdout
    sink = io.BytesIO()
    sys.stdin = io.TextIOWrapper(io.BytesIO(text.encode("utf-8")), encoding="utf-8")
    if output is not None:
        sys.stdout = io.TextIOWrapper(sink, encoding="utf-8")
    try:
        assert cli.callback is not None
        cli.callback(fmt=fmt, delimiter=None, download=None, **options)
        if output is not None:
            output.write_bytes(sink.getvalue())
    finally:
        sys.stdin, sys.stdout = stdin, stdout


def run(args: list[str]) -> int:
    """Entry point used by ``shrink.cli.main`` for ``shrink pack ...``."""
    try:
        result = _command().main(args=args, prog_name="shrink pack", standalone_mode=False)
    except click.ClickException as exc:
        exc.show()
        return exc.exit_code
    except click.exceptions.Exit as exc:
        return exc.exit_code
    except (KeyboardInterrupt, click.exceptions.Abort):
        return 130
    return result if isinstance(result, int) else 0

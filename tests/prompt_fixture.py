"""Stable Transformers 4.57.6 source-text corpus for regression prompts.

The old wheel is never installed, extracted to an import path, or executed.
Read its UTF-8 generation sources directly from the hash-verified archive.
Override the wheel location with QE_TEST_FIXTURE_WHEEL for offline runs.
"""
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

WHEEL_NAME = "transformers-4.57.6-py3-none-any.whl"
SHA256 = "4c9e9de11333ddfe5114bc872c9f370509198acf0b87a832a0ab9458e2bd0550"
PREFIX = "transformers/generation/"


def _verify(path: Path) -> None:
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != SHA256:
        raise RuntimeError(f"Unexpected regression fixture hash: {path} ({actual}); expected {SHA256}")


@lru_cache(maxsize=1)
def fixture_wheel() -> Path:
    override = os.environ.get("QE_TEST_FIXTURE_WHEEL")
    if override:
        path = Path(override).expanduser()
        _verify(path)
        return path
    root = Path.home() / ".cache" / "qengine" / "test-fixtures"
    path = root / WHEEL_NAME
    if not path.is_file():
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            tmp = Path(tmp)
            spec = tmp / "requirements.txt"
            spec.write_text(f"transformers==4.57.6 --hash=sha256:{SHA256}\n", encoding="utf-8")
            try:
                subprocess.run(
                    [sys.executable, "-m", "pip", "download", "--no-deps", "--only-binary=:all:",
                     "--require-hashes", "--index-url", "https://pypi.org/simple",
                     "--dest", str(tmp), "-r", str(spec)],
                    check=True,
                )
            except subprocess.CalledProcessError as exc:
                raise RuntimeError("Regression fixture unavailable; prefetch with python tests/prompt_fixture.py "
                                   "or set QE_TEST_FIXTURE_WHEEL to the verified wheel") from exc
            _verify(tmp / WHEEL_NAME)
            os.replace(tmp / WHEEL_NAME, path)
    _verify(path)
    return path


@lru_cache(maxsize=None)
def generation_source(name: str) -> str:
    if Path(name).name != name or not name.endswith(".py"):
        raise ValueError(f"Invalid generation fixture name: {name!r}")
    with zipfile.ZipFile(fixture_wheel()) as wheel:
        return wheel.read(PREFIX + name).decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")


def generation_corpus() -> str:
    with zipfile.ZipFile(fixture_wheel()) as wheel:
        names = sorted(n[len(PREFIX):] for n in wheel.namelist()
                       if n.startswith(PREFIX) and "/" not in n[len(PREFIX):] and n.endswith(".py"))
    if not names:
        raise RuntimeError("Missing generation sources in regression fixture")
    return "".join(generation_source(name) for name in names)


if __name__ == "__main__":
    print(f"Verified regression prompt corpus: {fixture_wheel()}")

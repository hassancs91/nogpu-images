"""What the three conversion scripts share: a plain refusal, and a result written whole or not."""

import contextlib
import shutil
import sys
import traceback
from pathlib import Path

MISSING = (
    "The conversion's packages are not installed in this Python. They are not the app's "
    "packages: pip install -r conversion/requirements.txt (see conversion/README.md)"
)


def refuse(message):
    """Stop before anything is written: one plain line, exit code 2."""
    print(message, file=sys.stderr, flush=True)
    raise SystemExit(2)


def new_place(path, what):
    """The place a result goes to, as a full path. It must not be there yet."""
    path = Path(path).resolve()
    if path.exists():
        refuse(f"{what} is already there, and nothing is overwritten: {path}")
    if not path.parent.is_dir():
        refuse(f"The folder for {what} does not exist: {path.parent}")
    return path


def remove(path):
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)


@contextlib.contextmanager
def whole(target):
    """Give a place beside the target to write to. It gets the target's name only when the
    work finished. A failure removes it, says one plain line and keeps the detail in a file."""
    part = target.with_name(target.name + ".part")
    remove(part)  # left by a run that was stopped
    try:
        yield part
        part.rename(target)
    except Exception as error:
        remove(part)
        detail = target.with_name(target.name + ".error.txt")
        detail.write_text(traceback.format_exc(), encoding="utf-8")
        line = str(error).strip().splitlines()[-1] if str(error).strip() else type(error).__name__
        print(f"It failed, and nothing was kept: {line}", file=sys.stderr, flush=True)
        if isinstance(error, MemoryError) or "bad alloc" in str(error).lower():
            print("The PC ran out of memory. Close other programs and try again.", file=sys.stderr)
        print(f"The detail is in {detail}", file=sys.stderr, flush=True)
        raise SystemExit(1) from None
    except BaseException:
        remove(part)  # stopped by hand
        raise

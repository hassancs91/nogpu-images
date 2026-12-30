"""Downloads the model's files one by one, continues where it stopped, and checks each file.

A file is written as <name>.part and gets its real name only when its SHA-256 is the published
one, so a file with its real name is always whole. The library of Hugging Face starts a file from
zero after a dropped connection, and the largest file here is 2.6 GB.
"""

import hashlib
import logging
import time
from pathlib import Path, PurePosixPath

import httpx

LOG = logging.getLogger("nogpu_images")
SUMS = "SHA256SUMS.txt"  # the published list: one line "<sha-256>  <file>" for each file
PIECE = 1024 * 1024
TRIES = 20  # tries in a row that bring nothing before it gives up (about 9 minutes)
LONGEST_WAIT = 30  # seconds between two tries


class DownloadProblem(Exception):
    """A file that could not be downloaded; the text is for the log."""


def published(text):
    """The list of files as {name: sha-256}. Refuses a name that would leave the model folder."""
    files = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        sha, _, name = line.strip().partition(" ")
        name = name.strip().lstrip("*")
        path = PurePosixPath(name)
        plain = name and not path.is_absolute() and ".." not in path.parts
        if len(sha) != 64 or not plain or "\\" in name or ":" in name:
            raise DownloadProblem(f"the list of files has a line that is not understood: {line!r}")
        files[name] = sha.lower()
    if not files:
        raise DownloadProblem("the list of files is empty")
    return files


def sha256(file):
    with Path(file).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def continue_part(client, url, part):
    """One request: adds to the part file what is still missing. Raises when it is cut short."""
    have = part.stat().st_size if part.is_file() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    with client.stream("GET", url, headers=headers) as answer:
        if have and answer.status_code == 416:  # nothing is left to send: the part is complete
            return
        answer.raise_for_status()
        goes_on = have and answer.status_code == 206
        with part.open("ab" if goes_on else "wb") as target:
            for piece in answer.iter_raw(PIECE):
                target.write(piece)


def worth_another_try(wrong):
    """A dropped line or a busy server passes; a missing file or a refusal does not."""
    if isinstance(wrong, httpx.HTTPStatusError):
        return wrong.response.status_code in (408, 429) or wrong.response.status_code >= 500
    return isinstance(wrong, httpx.TransportError)


def patiently(work, progress, pause=time.sleep):
    """Do the work again after each dropped connection, until TRIES in a row brought nothing."""
    empty, before = 0, progress()
    while True:
        try:
            return work()
        except httpx.HTTPError as wrong:
            now = progress()
            empty, before = (0 if now > before else empty + 1), now
            LOG.warning("the download was cut (%s), try %d", type(wrong).__name__, empty)
            if not worth_another_try(wrong) or empty >= TRIES:
                raise
        pause(min(2 ** (empty + 1), LONGEST_WAIT))


def fetch(client, url, target, sha, pause=time.sleep):
    """One file, whole and checked, or an exception. A whole file is not downloaded again."""
    if target.is_file():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")

    def size():
        return part.stat().st_size if part.is_file() else 0

    for _ in range(2):  # a part left by an older version of the file fails the check once
        patiently(lambda: continue_part(client, url, part), size, pause)
        if sha256(part) == sha:
            part.replace(target)
            return
        LOG.warning("%s is not the published file: once more from zero", target.name)
        part.unlink()
    raise DownloadProblem(f"{target.name} is not the published file")


def fetch_all(address, folder, pause=time.sleep):
    """Every published file into the folder. address: where the files are, without the last /."""
    folder = Path(folder)
    headers = {"User-Agent": "nogpu-images", "Accept-Encoding": "identity"}
    with httpx.Client(headers=headers, follow_redirects=True, timeout=30) as client:

        def read_list():
            answer = client.get(f"{address}/{SUMS}")
            answer.raise_for_status()
            return answer.text

        text = patiently(read_list, lambda: 0, pause)
        for name, sha in published(text).items():
            fetch(client, f"{address}/{name}", folder / name, sha, pause)
        (folder / SUMS).write_text(text, encoding="utf-8", newline="\n")

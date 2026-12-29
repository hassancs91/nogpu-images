"""The model's files on this PC: are they all there? If not, the first-run download."""

import logging
import os
import shutil
from pathlib import Path

from .settings import GB, MODEL_FILES, MODEL_REPO, MODEL_REVISION, MODEL_SIZE_GB

LOG = logging.getLogger("nogpu_images")
# the parts a picture needs, and the licence and notice files that travel with the model
WANTED = (
    "text_encoder/*",
    "transformer/*",
    "vae_decoder_8bit_sums/*",
    "tokenizer/*",
    "*.md",
    "*.txt",
    "LICENSE*",
    "NOTICE*",
    "Notice*",
)
NEEDED_FREE_GB = MODEL_SIZE_GB + 0.6


class ModelProblem(Exception):
    """The model is not usable, with a plain message for the person."""


def missing(folder):
    """The needed files that are not in the model folder (or are empty)."""
    folder = Path(folder)
    return [
        name
        for name in MODEL_FILES
        if not (folder / name).is_file() or (folder / name).stat().st_size == 0
    ]


def downloaded_gb(folder):
    """How much of the model is on the drive so far, half-finished files included."""
    total = 0
    try:
        for file in Path(folder).rglob("*"):
            if file.is_file():
                total += file.stat().st_size
    except OSError:
        pass
    return total / GB


def hub_download(folder):
    """The real download, from Hugging Face. It continues a download that was stopped."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")  # the download reports nothing extra
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import logging as hub_logging

    hub_logging.set_verbosity_error()  # no advice about tokens: the model needs no account

    snapshot_download(
        repo_id=MODEL_REPO,
        revision=MODEL_REVISION,
        local_dir=str(folder),
        allow_patterns=list(WANTED),
    )


def ensure(folder, own_folder=False, download=hub_download, say=print):
    """Make sure the model is in the folder; download it the first time. Returns the folder.

    own_folder: the person named this folder themselves, so nothing is downloaded into it.
    Raises ModelProblem with a plain message; the detail goes to the log.
    """
    folder = Path(folder)
    lacking = missing(folder)
    if not lacking:
        return folder
    if own_folder:
        raise ModelProblem(
            f"The model folder {folder} is not complete: {lacking[0]} is missing. "
            f"It must hold: {', '.join(MODEL_FILES)}."
        )
    try:
        folder.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(folder).free / GB
    except OSError as wrong:
        LOG.exception("the model folder could not be made")
        raise ModelProblem(f"The model folder could not be made: {folder}") from wrong
    still_needed = NEEDED_FREE_GB - downloaded_gb(folder)
    if free < still_needed:
        raise ModelProblem(
            f"The drive has {free:.1f} GB free and the model needs {still_needed:.1f} GB more. "
            "Free some space and start again."
        )
    say(
        f"Downloading the model, about {MODEL_SIZE_GB} GB, from "
        f"https://huggingface.co/{MODEL_REPO}\ninto {folder}\n"
        "This happens once. If it stops, start the app again: it continues where it stopped."
    )
    try:
        download(folder)
    except Exception as wrong:
        LOG.exception("the model download failed")
        raise ModelProblem(
            "The model could not be downloaded. Check the internet connection and start the "
            f"app again: it continues where it stopped. ({type(wrong).__name__})"
        ) from wrong
    lacking = missing(folder)
    if lacking:
        LOG.error("after the download these files are missing: %s", lacking)
        raise ModelProblem(
            f"The download finished but {lacking[0]} is missing in {folder}. "
            "Start the app again to try once more."
        )
    say("The model is downloaded.")
    return folder

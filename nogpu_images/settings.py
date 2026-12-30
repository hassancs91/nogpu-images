"""The app's settings: its names, places and limits, read from the command line or the environment.

Every value is checked here. A bad value raises SettingProblem with a plain message.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

APP_NAME = "NoGPU Images"
ROOT = Path(__file__).resolve().parent.parent  # the folder that holds this package

# the converted model on Hugging Face: the one place that names it
MODEL_REPO = "hassancs91/sana-sprint-0.6b-openvino-int8"
MODEL_REVISION = "main"  # main is the newest files; a commit id here fixes the files for good
MODEL_NAME = "sana-sprint-0.6b-openvino-int8"
MODEL_SIZE_GB = 3.4
# what a picture needs, as paths inside the model folder
MODEL_FILES = (
    "text_encoder/openvino_model.xml",
    "text_encoder/openvino_model.bin",
    "transformer/openvino_model.xml",
    "transformer/openvino_model.bin",
    "vae_decoder_8bit_sums/openvino_model.xml",
    "vae_decoder_8bit_sums/openvino_model.bin",
    "tokenizer/tokenizer.json",
)

FAST, LOW_MEMORY, AUTO = "fast", "low-memory", "auto"
SETUPS = {
    FAST: "everything stays in memory (about 8 GB of RAM)",
    LOW_MEMORY: "the prompt reader leaves memory before the next step (about 5 GB of RAM)",
}
# free RAM each setup wants before it starts; the app itself holds 7.6 GB and 4.4 to 4.7 GB
FREE_GB = {FAST: 9.0, LOW_MEMORY: 5.0}
DEFAULT_PORT = 8188
GB = 10**9

CHOICE_FILE = ROOT / "settings.json"  # the setup chosen on the page, kept for the next start

# the names read from the environment
ENV_MODEL_DIR = "NOGPU_IMAGES_MODEL_DIR"
ENV_PICTURES_DIR = "NOGPU_IMAGES_PICTURES_DIR"
ENV_SETUP = "NOGPU_IMAGES_SETUP"
ENV_THREADS = "NOGPU_IMAGES_THREADS"
ENV_PORT = "NOGPU_IMAGES_PORT"


class SettingProblem(Exception):
    """A setting that cannot be used, with a plain message for the person."""


@dataclass(frozen=True)
class Settings:
    model_dir: Path  # the folder that holds text_encoder/, transformer/ and the rest
    own_model_dir: bool  # True: the person named the folder, so nothing is downloaded into it
    pictures_dir: Path
    setup: str  # fast, low-memory or auto; empty: not chosen (command line, environment)
    threads: int  # 0: every core
    port: int


def cores():
    """The logical cores of this PC."""
    return os.cpu_count() or 1


def whole_number(text, name, lowest, highest):
    try:
        number = int(str(text).strip())
    except ValueError:
        raise SettingProblem(f"{name} must be a whole number, not {text!r}.") from None
    if not lowest <= number <= highest:
        raise SettingProblem(f"{name} must be from {lowest} to {highest}, not {number}.")
    return number


def folder(text, name):
    text = str(text).strip()
    if not text or "\x00" in text or len(text) > 1000:
        raise SettingProblem(f"{name} is not a usable folder path.")
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    if path.is_file():
        raise SettingProblem(f"{name} names a file, not a folder: {path}")
    return path


def setup_name(text):
    name = str(text).strip().lower().replace("_", "-")
    if name not in (*SETUPS, AUTO):
        raise SettingProblem(f"The setup is {FAST}, {LOW_MEMORY} or {AUTO}, not {text!r}.")
    return name


def read(given=None, env=None):
    """The settings: a value given on the command line wins, then the environment, then the default.

    given: a dict with the keys model_dir, pictures_dir, setup, threads, port (None: not given).
    """
    given = given or {}
    env = os.environ if env is None else env

    def value(key, env_name):
        chosen = given.get(key)
        return chosen if chosen not in (None, "") else env.get(env_name) or None

    model = value("model_dir", ENV_MODEL_DIR)
    pictures = value("pictures_dir", ENV_PICTURES_DIR)
    setup = value("setup", ENV_SETUP)
    threads = value("threads", ENV_THREADS)
    port = value("port", ENV_PORT)
    return Settings(
        model_dir=folder(model, "The model folder") if model else ROOT / "models" / MODEL_NAME,
        own_model_dir=bool(model),
        pictures_dir=folder(pictures, "The pictures folder") if pictures else ROOT / "pictures",
        setup=setup_name(setup) if setup else "",
        threads=whole_number(threads, "The number of threads", 0, cores()) if threads else 0,
        port=whole_number(port, "The port", 1024, 65535) if port else DEFAULT_PORT,
    )


def saved_setup(file):
    """The setup chosen on the page the last time, or empty."""
    try:
        name = json.loads(Path(file).read_text(encoding="utf-8")).get("setup", "")
    except (OSError, ValueError, AttributeError):
        return ""
    return name if name in SETUPS else ""


def save_setup(file, name):
    """Remember the setup chosen on the page: the whole file or nothing."""
    if name not in SETUPS:
        raise SettingProblem(f"The setup is {FAST} or {LOW_MEMORY}, not {name!r}.")
    part = Path(file).with_name(Path(file).name + ".part")
    part.write_text(json.dumps({"setup": name}) + "\n", encoding="utf-8")
    part.replace(file)


def engine_threads(threads):
    """What the engine is asked for: every core unless a smaller number is set.

    Left alone, the engine uses only the fast cores of a mixed CPU for 8-bit models. All cores
    give the same pixels in less time.
    """
    return {"INFERENCE_NUM_THREADS": threads or cores(), "SCHEDULING_CORE_TYPE": "ANY_CORE"}


def pick_setup(wanted, free_gb):
    """The setup to start with, and a warning when the free RAM is under what it wants."""
    setup = wanted
    if wanted in ("", AUTO):
        setup = FAST if free_gb >= FREE_GB[FAST] else LOW_MEMORY
    warning = ""
    if free_gb < FREE_GB[setup]:
        warning = (
            f"Only {free_gb:.1f} GB of RAM is free and the {setup} setup wants about "
            f"{FREE_GB[setup]:.0f} GB: pictures may be slow. Close other programs if you can."
        )
    return setup, warning

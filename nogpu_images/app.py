"""The app: a page in the browser where you type a prompt and get a 1024 px picture made on the CPU.

Start it with setup-and-run.cmd, or: python -m nogpu_images
It answers only this PC (127.0.0.1) and keeps every picture in the pictures folder.
Exit code: 0 stopped by you, 2 refused or stopped (a plain line says why).
"""

import argparse
import base64
import io
import json
import logging
import random
import threading
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import psutil

from . import model_files, settings
from .meter import Meter
from .painter import painter_for
from .settings import APP_NAME, GB, MODEL_SIZE_GB, SETUPS

HERE = Path(__file__).resolve().parent
LONGEST = 1000  # characters in a prompt
FONTS = ("/fonts/schibsted.woff2", "/fonts/newsreader-display.woff2")
WARM_UP = "a red fox in a forest"  # the first picture is slower, so one is made at the start
LOG = logging.getLogger("nogpu_images")


class App:
    """What the page talks to: one picture at a time."""

    def __init__(self, chosen, setup):
        self.settings, self.setup = chosen, setup
        self.painter, self.problem = None, ""
        self.loading, self.downloading = "Loading the model", False
        self.busy = threading.Lock()
        self.meter = Meter()
        self.stage, self.grid = "", ""
        self.made = []  # since the program started, oldest first
        self.progress = (0.0, "")  # when the download was last measured, and what it said

    def load(self):
        """Get the model (the first time: download it), load the setup, make one picture."""
        with self.busy:
            try:
                self.downloading = bool(model_files.missing(self.settings.model_dir))
                model = model_files.ensure(self.settings.model_dir, self.settings.own_model_dir)
                self.downloading = False
                painter = painter_for(self.setup, model, self.settings.threads)
                painter.paint(WARM_UP, 1)
                self.painter, self.problem = painter, ""
                print(f"Ready ({self.setup} setup) at {self.address()}", flush=True)
            except model_files.ModelProblem as wrong:
                self.failed(str(wrong), detail=False)
            except Exception:
                self.failed("The model could not be loaded.")
            finally:
                self.downloading = False

    def address(self):
        return f"http://127.0.0.1:{self.settings.port}"

    def switch(self, setup):
        """Change the setup: the loaded parts leave RAM and the other setup is loaded."""
        if setup not in SETUPS:
            raise ValueError("That setup does not exist.")
        if not self.busy.acquire(blocking=False):
            raise ValueError("Wait until the picture or the loading is finished.")
        try:
            if setup == self.setup and self.painter:
                return
            old, self.painter, self.setup = self.painter, None, setup
            if old:
                old.close()
            try:
                settings.save_setup(settings.CHOICE_FILE, setup)
            except OSError:
                LOG.exception("the chosen setup could not be saved")
        finally:
            self.busy.release()
        threading.Thread(target=self.load, daemon=True).start()

    def loading_text(self):
        if not self.downloading:
            return self.loading
        now = time.monotonic()
        if now - self.progress[0] > 1:  # counting the files is slow: once a second is enough
            done = min(model_files.downloaded_gb(self.settings.model_dir), MODEL_SIZE_GB)
            text = f"Downloading the model: {done:.1f} of {MODEL_SIZE_GB} GB"
            self.progress = (now, text)
        return self.progress[1]

    def failed(self, message, detail=True):
        self.problem = message
        if detail:
            LOG.exception(message)
            message += f" Details: {log_file(self.settings)}"
        else:
            LOG.error(message)
        print(message, flush=True)

    def tell(self, stage, grid):
        self.stage, self.grid = stage, small_view(grid)

    def make(self, prompt, seed):
        with self.busy:
            if not self.painter:
                raise LookupError("The model is still loading.")
            self.meter.making = True
            start, before = time.perf_counter(), self.meter.cpu_seconds()
            try:
                picture, seconds, parts = self.painter.paint(prompt, seed, self.tell)
            finally:
                self.meter.making, self.stage, self.grid = False, "", ""
            cpu = self.meter.percent(self.meter.cpu_seconds() - before, seconds)
            ram = self.meter.top_ram(start)
            setup = self.setup
        shown = io.BytesIO()
        picture.save(shown, "JPEG", quality=95)  # quick to pack; the PNG is kept on the drive
        name = f"{datetime.now():%Y%m%d-%H%M%S}-{seed}"
        facts = {
            "seconds": round(seconds, 2),
            "parts": parts,
            "ram_gb": ram,
            "cpu_percent": round(cpu),
            "seed": seed,
            "setup": setup,
            "file": f"{name}.png",
        }
        # not a daemon: a picture that was made is saved even when the app is closed right after
        saving = threading.Thread(target=self.keep, args=(picture, name, prompt, facts))
        saving.daemon = False
        saving.start()
        return shown.getvalue(), facts

    def keep(self, picture, name, prompt, facts):
        out = self.settings.pictures_dir
        try:
            out.mkdir(parents=True, exist_ok=True)
            picture.save(out / f"{name}.png")
            self.made.append({"prompt": prompt} | facts)
            with (out / "pictures.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"prompt": prompt} | facts) + "\n")
        except OSError:
            self.failed("The picture was made but could not be saved.")


def log_file(chosen):
    return chosen.pictures_dir / "nogpu-images.log"


def small_view(grid):
    """The model's own 32 x 32 grid as colours: its 32 numbers a square, squeezed into 3."""
    rows = grid.reshape(grid.shape[0], -1).T
    rows = rows - rows.mean(0)
    _, directions = np.linalg.eigh(rows.T @ rows)
    colours = rows @ directions[:, -3:][:, ::-1]
    colours = (colours / (4 * colours.std(0) + 1e-6) + 0.5).clip(0, 1) * 255
    return base64.b64encode(colours.astype("uint8").tobytes()).decode()


def asked(body):
    """The prompt and the seed from the page, checked. Raises ValueError with a plain message."""
    try:
        given = json.loads(body)
        prompt, seed = given["prompt"], given.get("seed")
    except (ValueError, KeyError, TypeError, AttributeError):
        raise ValueError("The request was not understood.") from None
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Type a prompt first.")
    if len(prompt) > LONGEST:
        raise ValueError(f"The prompt is too long: {LONGEST} characters at most.")
    if seed is None:
        seed = random.randrange(2**31)
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("The seed is a whole number, 0 or more.")
    return prompt.strip(), seed


def asked_setup(body):
    """The setup the page asks for, checked. Raises ValueError with a plain message."""
    try:
        name = json.loads(body)["setup"]
    except (ValueError, KeyError, TypeError):
        raise ValueError("The request was not understood.") from None
    if name not in SETUPS:
        raise ValueError("That setup does not exist.")
    return name


class Handler(BaseHTTPRequestHandler):
    app = None

    def log_message(self, *_):
        pass

    def answer(self, code, kind, body, facts=None):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if facts:
            self.send_header("X-Facts", json.dumps(facts))
        self.end_headers()
        self.wfile.write(body)

    def say(self, code, **what):
        self.answer(code, "application/json", json.dumps(what).encode())

    def from_this_pc(self):
        """Only a page opened at this PC's own address may talk to the app."""
        port = self.app.settings.port
        return self.headers.get("Host", "") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def do_GET(self):
        place, app = urlsplit(self.path), self.app
        if not self.from_this_pc():
            self.say(404, problem="Nothing here.")
        elif place.path == "/":
            self.answer(200, "text/html; charset=utf-8", (HERE / "page.html").read_bytes())
        elif place.path in FONTS:
            self.answer(200, "font/woff2", (HERE / place.path[1:]).read_bytes())
        elif place.path == "/state":
            try:
                after = float(parse_qs(place.query).get("after", ["0"])[0])
            except ValueError:
                return self.say(400, problem="The request was not understood.")
            self.say(
                200,
                ready=bool(app.painter),
                problem=app.problem,
                loading=app.loading_text(),
                setup=app.setup,
                stage=app.stage,
                grid=app.grid,
                readings=app.meter.after(after),
            )
        elif place.path == "/pictures":
            self.say(200, pictures=app.made)
        elif place.path.removeprefix("/pictures/") in [p["file"] for p in app.made]:
            file = app.settings.pictures_dir / place.path.removeprefix("/pictures/")
            try:
                self.answer(200, "image/png", file.read_bytes())
            except FileNotFoundError:
                self.say(404, problem="That picture was moved or deleted.")
        else:
            self.say(404, problem="Nothing here.")
        return None

    def do_POST(self):
        size = self.headers.get("Content-Length", "")
        if not size.isdigit() or int(size) > 20_000:
            return self.say(400, problem="The request is too long.")
        body = self.rfile.read(int(size))  # read before any answer, so the connection ends cleanly
        # only this page may ask: another website cannot send this content type unasked
        json_sent = self.headers.get("Content-Type") == "application/json"
        if self.path not in ("/make", "/setup") or not json_sent or not self.from_this_pc():
            return self.say(404, problem="Nothing here.")
        if self.path == "/setup":
            try:
                self.app.switch(asked_setup(body))
            except ValueError as wrong:
                return self.say(400, problem=str(wrong))
            return self.say(200, setup=self.app.setup)
        try:
            prompt, seed = asked(body)
        except ValueError as wrong:
            return self.say(400, problem=str(wrong))
        if not self.app.painter:
            return self.say(503, problem="The model is still loading.")
        try:
            picture, facts = self.app.make(prompt, seed)
        except LookupError as wrong:
            return self.say(503, problem=str(wrong))
        except Exception:
            self.app.failed("The picture could not be made.")
            return self.say(500, problem="The picture could not be made.")
        return self.answer(200, "image/jpeg", picture, facts)


def from_command_line(arguments=None):
    parser = argparse.ArgumentParser(
        prog="python -m nogpu_images", description=f"{APP_NAME}: AI pictures made on the CPU."
    )
    parser.add_argument("--setup", help="fast, low-memory or auto (default: auto)")
    parser.add_argument("--threads", help="threads for the engine; 0 or nothing: every core")
    parser.add_argument("--model-dir", help="a folder that already holds the model's files")
    parser.add_argument("--pictures-dir", help="where the pictures are kept")
    parser.add_argument("--port", help=f"the page's port (default: {settings.DEFAULT_PORT})")
    parser.add_argument("--no-browser", action="store_true", help="do not open the page")
    args = parser.parse_args(arguments)
    given = {key: value for key, value in vars(args).items() if key != "no_browser"}
    return settings.read(given), args.no_browser


def start_log(chosen):
    try:
        chosen.pictures_dir.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            filename=log_file(chosen),
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(message)s",
            encoding="utf-8",
        )
    except OSError:
        raise settings.SettingProblem(
            f"The pictures folder cannot be written: {chosen.pictures_dir}"
        ) from None


def main(arguments=None):
    try:
        chosen, no_browser = from_command_line(arguments)
        start_log(chosen)
    except settings.SettingProblem as wrong:
        print(f"Stopped: {wrong}", flush=True)
        return 2
    wanted = chosen.setup or settings.saved_setup(settings.CHOICE_FILE)
    setup, warning = settings.pick_setup(wanted, psutil.virtual_memory().available / GB)
    if warning:
        print(warning, flush=True)
    LOG.info("starting: %s setup, threads %s", setup, chosen.threads or "all")
    Handler.app = app = App(chosen, setup)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", chosen.port), Handler)
    except OSError:
        print(f"Stopped: port {chosen.port} is in use. Is {APP_NAME} already open?", flush=True)
        return 2
    app.meter.start()
    threading.Thread(target=app.load, daemon=True).start()
    print(f"{APP_NAME}, {setup} setup: {SETUPS[setup]}.", flush=True)
    print("Loading the model. Close this window to stop the app.", flush=True)
    if not no_browser:
        webbrowser.open(app.address())
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
    return 0

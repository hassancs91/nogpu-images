"""The app's own checks and its small web server, with a made-up painter: no model is needed."""

import http.client
import json
import re
import threading
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
from PIL import Image

from nogpu_images import app, settings


class FakePainter:
    def paint(self, prompt, seed, tell=None):
        tell("Removing the noise", np.zeros((32, 32, 32), np.float32))
        return Image.new("RGB", (8, 8), (seed % 256, 0, 0)), 0.01, {"step": 0.0}

    def close(self):
        pass


@pytest.fixture
def running(tmp_path, monkeypatch):
    """The server on a free port of this PC, with a loaded made-up painter."""
    monkeypatch.setattr(settings, "CHOICE_FILE", tmp_path / "settings.json")
    server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    port = server.server_address[1]
    chosen = settings.read({"pictures_dir": str(tmp_path / "pictures"), "port": str(port)}, env={})
    monkeypatch.setattr(app.Handler, "app", app.App(chosen, "fast"))
    app.Handler.app.painter = FakePainter()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield app.Handler.app, port
    server.shutdown()
    server.server_close()


def call(port, method, path, body=None, headers=None):
    link = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    sent = {"Content-Type": "application/json"} if body is not None else {}
    link.request(method, path, body=body, headers=sent | (headers or {}))
    answer = link.getresponse()
    data = answer.read()
    link.close()
    return answer, data


def test_a_prompt_and_seed_are_checked():
    assert app.asked('{"prompt": " a cat ", "seed": 7}') == ("a cat", 7)
    assert 0 <= app.asked('{"prompt": "a cat"}')[1] < 2**31
    for bad in ("", "[]", '{"seed": 1}', '{"prompt": "  "}', '{"prompt": 5}'):
        with pytest.raises(ValueError):
            app.asked(bad)
    for seed in ("-1", "1.5", '"7"', "true", str(2**31)):
        with pytest.raises(ValueError):
            app.asked(f'{{"prompt": "a cat", "seed": {seed}}}')
    with pytest.raises(ValueError, match="too long"):
        app.asked(json.dumps({"prompt": "x" * 1001}))


def test_a_setup_name_is_checked():
    assert app.asked_setup('{"setup": "low-memory"}') == "low-memory"
    for bad in ("", "{}", '{"setup": "turbo"}', '{"setup": 1}', '["fast"]'):
        with pytest.raises(ValueError):
            app.asked_setup(bad)


def test_the_grid_view_is_32_by_32_colours():
    import base64

    grid = np.random.default_rng(0).standard_normal((32, 32, 32)).astype(np.float32)
    assert len(base64.b64decode(app.small_view(grid))) == 32 * 32 * 3


def test_the_page_and_its_state_are_served(running):
    _, port = running
    answer, page = call(port, "GET", "/")
    assert answer.status == 200 and b"<title>NoGPU Images</title>" in page
    answer, data = call(port, "GET", "/state")
    state = json.loads(data)
    assert state["ready"] and state["setup"] == "fast" and state["problem"] == ""
    # every font the page asks for comes from this folder, with its licence beside it: no internet
    fonts = re.findall(r"url\((/fonts/[\w-]+)\.woff2\)", page.decode())
    assert len(fonts) == 2 and b"http" not in page
    for font in fonts:
        assert call(port, "GET", font + ".woff2")[0].status == 200
        assert (app.HERE / f"{font[1:]}-OFL.txt").is_file()
    assert call(port, "GET", "/state?after=abc")[0].status == 400
    assert call(port, "GET", "/../settings.py")[0].status == 404


def test_a_picture_is_made_and_kept(running):
    made, port = running
    answer, data = call(port, "POST", "/make", json.dumps({"prompt": "a cat", "seed": 3}))
    facts = json.loads(answer.headers["X-Facts"])
    assert answer.status == 200 and data[:2] == b"\xff\xd8"  # a JPEG for the page
    assert facts["seed"] == 3 and facts["setup"] == "fast"
    for thread in threading.enumerate():  # the PNG is saved beside the answer
        if thread is not threading.current_thread() and not thread.daemon:
            thread.join(10)
    assert (made.settings.pictures_dir / facts["file"]).is_file()
    assert call(port, "GET", "/pictures/" + facts["file"])[0].status == 200
    assert call(port, "GET", "/pictures/pictures.jsonl")[0].status == 404


def test_bad_requests_get_a_plain_answer(running):
    made, port = running
    answer, data = call(port, "POST", "/make", json.dumps({"prompt": ""}))
    assert answer.status == 400 and json.loads(data) == {"problem": "Type a prompt first."}
    # another website can only send a form, and it does not know this PC's address as the host
    form = {"Content-Type": "text/plain"}
    assert call(port, "POST", "/make", '{"prompt": "a cat"}', form)[0].status == 404
    assert call(port, "GET", "/state", headers={"Host": "example.com"})[0].status == 404
    too_long = {"Content-Length": "30000"}  # refused by its size, before any of it is read
    assert call(port, "POST", "/make", "", too_long)[0].status == 400
    made.painter = None
    answer, data = call(port, "POST", "/make", json.dumps({"prompt": "a cat"}))
    assert answer.status == 503 and "loading" in json.loads(data)["problem"]


def test_the_setup_is_changed_from_the_page_and_kept(running, monkeypatch):
    made, port = running
    loaded = threading.Event()
    monkeypatch.setattr(made, "load", loaded.set)  # no model here: only the hand-over is tested
    assert call(port, "POST", "/setup", '{"setup": "turbo"}')[0].status == 400
    answer, data = call(port, "POST", "/setup", '{"setup": "low-memory"}')
    assert answer.status == 200 and json.loads(data) == {"setup": "low-memory"}
    assert loaded.wait(10) and made.painter is None and made.setup == "low-memory"
    assert settings.saved_setup(settings.CHOICE_FILE) == "low-memory"
    with made.busy:  # while a picture is made, the setup stays
        answer, data = call(port, "POST", "/setup", '{"setup": "fast"}')
    assert answer.status == 400 and "Wait" in json.loads(data)["problem"]


def test_a_failed_loading_is_shown_as_a_plain_problem(running, monkeypatch, capsys):
    made, _ = running
    made.painter = None

    def offline(folder, own_folder=False):
        raise app.model_files.ModelProblem("The model could not be downloaded.")

    monkeypatch.setattr(app.model_files, "ensure", offline)
    made.load()
    assert made.problem == "The model could not be downloaded." and made.painter is None
    assert "Traceback" not in capsys.readouterr().out


def test_bad_settings_stop_the_start_with_one_line(capsys):
    assert app.main(["--port", "80", "--no-browser"]) == 2
    assert capsys.readouterr().out.startswith("Stopped: The port")

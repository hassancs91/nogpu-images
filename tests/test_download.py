"""The download, against a small server on this PC that drops the line on purpose."""

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from nogpu_images import download
from nogpu_images.download import DownloadProblem

BIG = bytes(range(256)) * 4000  # about 1 MB
FILES = {"part_a/model.bin": BIG, "LICENSE.md": b"free"}


def sums(files):
    return "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in files.items())


@pytest.fixture
def server(monkeypatch):
    """A server with FILES. .cuts: after how many bytes each next answer is dropped."""
    monkeypatch.setattr(download, "PIECE", 10_000)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            it = self.server
            data = it.files.get(self.path[1:])
            asked = self.headers.get("Range")
            it.asked.append((self.path[1:], asked))
            if self.path[1:] in it.refused:
                return self.send_error(it.refused[self.path[1:]])
            if data is None:
                return self.send_error(404)
            start = int(asked[6:-1]) if asked and it.ranges else 0
            if start and start >= len(data):
                return self.send_error(416)
            rest = data[start:]
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(rest)))
            self.end_headers()
            if len(rest) > 1000 and it.cuts:
                rest = rest[: it.cuts.pop(0)]
            self.wfile.write(rest)  # a cut answer is shorter than it said, then the line closes
            return None

        def log_message(self, *_):
            pass

    it = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    it.files = {**FILES, download.SUMS: sums(FILES).encode()}
    it.cuts, it.asked, it.refused, it.ranges = [], [], {}, True
    it.address = f"http://127.0.0.1:{it.server_port}"
    threading.Thread(target=it.serve_forever, daemon=True).start()
    yield it
    it.shutdown()
    it.server_close()


def fetch(server, folder):
    download.fetch_all(server.address, folder, pause=lambda seconds: None)


def whole(folder):
    return all((folder / name).read_bytes() == data for name, data in FILES.items())


def test_every_published_file_arrives(server, tmp_path):
    fetch(server, tmp_path)
    assert whole(tmp_path) and not list(tmp_path.rglob("*.part"))


def test_a_dropped_line_continues_from_the_middle(server, tmp_path):
    server.cuts = [400_000, 300_000]
    fetch(server, tmp_path)
    assert whole(tmp_path)
    starts = [r for name, r in server.asked if name == "part_a/model.bin"]
    assert starts[0] is None and len(starts) == 3
    assert int(starts[1][6:-1]) > 300_000 and int(starts[2][6:-1]) > 600_000


def test_the_next_start_of_the_app_continues_too(server, tmp_path):
    (tmp_path / "part_a").mkdir()
    (tmp_path / "part_a/model.bin.part").write_bytes(BIG[:500_000])
    fetch(server, tmp_path)
    assert whole(tmp_path)
    assert ("part_a/model.bin", "bytes=500000-") in server.asked


def test_a_part_that_was_already_complete_is_used(server, tmp_path):
    (tmp_path / "part_a").mkdir()
    (tmp_path / "part_a/model.bin.part").write_bytes(BIG)
    fetch(server, tmp_path)
    assert whole(tmp_path)


def test_a_server_that_cannot_continue_starts_the_file_again(server, tmp_path):
    server.cuts, server.ranges = [400_000], False
    fetch(server, tmp_path)
    assert whole(tmp_path)


def test_a_part_of_another_version_is_thrown_away(server, tmp_path):
    (tmp_path / "part_a").mkdir()
    (tmp_path / "part_a/model.bin.part").write_bytes(b"z" * 500_000)
    fetch(server, tmp_path)
    assert whole(tmp_path)


def test_a_wrong_file_never_gets_its_real_name(server, tmp_path):
    server.files["part_a/model.bin"] = b"z" * len(BIG)
    with pytest.raises(DownloadProblem):
        fetch(server, tmp_path)
    assert not (tmp_path / "part_a/model.bin").exists()


def test_whole_files_are_not_downloaded_again(server, tmp_path):
    fetch(server, tmp_path)
    server.asked.clear()
    fetch(server, tmp_path)
    assert server.asked == [(download.SUMS, None)]


def test_it_gives_up_after_many_tries_that_bring_nothing(server, tmp_path):
    server.refused = {"part_a/model.bin": 503}
    with pytest.raises(httpx.HTTPStatusError):
        fetch(server, tmp_path)
    assert len([1 for name, _ in server.asked if name == "part_a/model.bin"]) == download.TRIES


def test_a_missing_file_is_not_asked_for_again_and_again(server, tmp_path):
    server.refused = {"part_a/model.bin": 404}
    with pytest.raises(httpx.HTTPStatusError):
        fetch(server, tmp_path)
    assert len([1 for name, _ in server.asked if name == "part_a/model.bin"]) == 1


@pytest.mark.parametrize("name", ["../out.txt", "/etc/x", "C:/x", "a\\..\\b", ""])
def test_a_name_outside_the_model_folder_is_refused(name):
    with pytest.raises(DownloadProblem):
        download.published(f"{'a' * 64}  {name}\n")


def test_an_empty_list_is_refused():
    with pytest.raises(DownloadProblem):
        download.published("\n")

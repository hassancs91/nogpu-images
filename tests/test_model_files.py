"""The model's files: what is missing, and the first-run download with a fake internet."""

import pytest

from nogpu_images import model_files, settings
from nogpu_images.model_files import ModelProblem


def fill(folder, names=settings.MODEL_FILES):
    for name in names:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(b"x")


def test_the_repo_is_named_in_one_place():
    assert settings.MODEL_REPO == "hassancs91/sana-sprint-0.6b-openvino-int8"
    assert len(settings.MODEL_FILES) == 7


def test_missing_names_what_is_not_there(tmp_path):
    assert model_files.missing(tmp_path) == list(settings.MODEL_FILES)
    fill(tmp_path)
    assert model_files.missing(tmp_path) == []
    (tmp_path / "tokenizer/tokenizer.json").write_bytes(b"")  # an empty file is not a file
    assert model_files.missing(tmp_path) == ["tokenizer/tokenizer.json"]


def test_a_complete_folder_is_not_downloaded_again(tmp_path):
    fill(tmp_path)

    def never(folder):
        raise AssertionError("no download was needed")

    assert model_files.ensure(tmp_path, download=never) == tmp_path


def test_the_first_run_downloads_into_the_folder(tmp_path):
    folder, said = tmp_path / "models" / "m", []
    assert model_files.ensure(folder, download=fill, say=said.append) == folder
    assert model_files.missing(folder) == []
    assert settings.MODEL_REPO in said[0] and "downloaded" in said[-1]


def test_a_failed_download_is_a_plain_message(tmp_path):
    def offline(folder):
        raise ConnectionError("no route to host 10.0.0.1")

    with pytest.raises(ModelProblem) as stopped:
        model_files.ensure(tmp_path / "m", download=offline, say=lambda text: None)
    assert "could not be downloaded" in str(stopped.value)
    assert "10.0.0.1" not in str(stopped.value)  # the raw error stays in the log


def test_a_download_that_leaves_a_file_out_is_reported(tmp_path):
    def half(folder):
        fill(folder, settings.MODEL_FILES[:3])

    with pytest.raises(ModelProblem) as stopped:
        model_files.ensure(tmp_path / "m", download=half, say=lambda text: None)
    assert settings.MODEL_FILES[3] in str(stopped.value)


def test_nothing_is_downloaded_into_a_folder_the_person_named(tmp_path):
    def never(folder):
        raise AssertionError("the person's own folder is left alone")

    with pytest.raises(ModelProblem) as stopped:
        model_files.ensure(tmp_path, own_folder=True, download=never)
    assert "not complete" in str(stopped.value)


def test_a_full_drive_stops_before_the_download(tmp_path, monkeypatch):
    class Usage:
        free = 10**9

    monkeypatch.setattr(model_files.shutil, "disk_usage", lambda folder: Usage)

    def never(folder):
        raise AssertionError("no room, no download")

    with pytest.raises(ModelProblem) as stopped:
        model_files.ensure(tmp_path / "m", download=never)
    assert "free" in str(stopped.value)


def test_the_real_download_asks_for_the_one_repo(tmp_path, monkeypatch):
    import huggingface_hub

    asked = {}
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **named: asked.update(named))
    model_files.hub_download(tmp_path)
    assert asked["repo_id"] == settings.MODEL_REPO
    assert asked["local_dir"] == str(tmp_path)
    assert "text_encoder/*" in asked["allow_patterns"]


def test_downloaded_gb_counts_the_files(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "part").write_bytes(b"x" * 2_000_000)
    assert model_files.downloaded_gb(tmp_path) == pytest.approx(0.002)
    assert model_files.downloaded_gb(tmp_path / "not there") == 0


def test_a_failed_download_prints_no_raw_error(tmp_path, capfd):
    def offline(folder):
        raise ConnectionError("raw detail")

    with pytest.raises(ModelProblem):
        model_files.ensure(tmp_path / "m", download=offline, say=lambda text: None)
    printed = capfd.readouterr()
    assert "raw detail" not in printed.out + printed.err

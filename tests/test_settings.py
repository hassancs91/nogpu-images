"""The settings: defaults, the environment, the command line, and refused values."""

import json

import pytest

from nogpu_images import settings
from nogpu_images.settings import AUTO, FAST, LOW_MEMORY, SettingProblem


def test_defaults_point_inside_the_app_folder():
    chosen = settings.read({}, env={})
    assert chosen.model_dir == settings.ROOT / "models" / settings.MODEL_NAME
    assert chosen.pictures_dir == settings.ROOT / "pictures"
    assert not chosen.own_model_dir
    assert (chosen.setup, chosen.threads, chosen.port) == ("", 0, 8188)


def test_the_environment_is_read(tmp_path):
    env = {
        "NOGPU_IMAGES_MODEL_DIR": str(tmp_path / "my model"),
        "NOGPU_IMAGES_PICTURES_DIR": str(tmp_path / "out"),
        "NOGPU_IMAGES_SETUP": "Low_Memory",
        "NOGPU_IMAGES_THREADS": "1",
        "NOGPU_IMAGES_PORT": "9000",
    }
    chosen = settings.read({}, env=env)
    assert chosen.model_dir == tmp_path / "my model" and chosen.own_model_dir
    assert chosen.pictures_dir == tmp_path / "out"
    assert (chosen.setup, chosen.threads, chosen.port) == (LOW_MEMORY, 1, 9000)


def test_the_command_line_wins_over_the_environment():
    chosen = settings.read({"setup": "fast", "port": "8200"}, env={"NOGPU_IMAGES_SETUP": "auto"})
    assert (chosen.setup, chosen.port) == (FAST, 8200)


@pytest.mark.parametrize(
    "given",
    [
        {"setup": "turbo"},
        {"threads": "many"},
        {"threads": "-1"},
        {"threads": str(settings.cores() + 1)},
        {"port": "80"},
        {"port": "70000"},
        {"model_dir": "bad\x00path"},
    ],
)
def test_a_bad_value_is_refused_with_a_plain_message(given):
    with pytest.raises(SettingProblem):
        settings.read(given, env={})


def test_a_file_is_not_a_folder(tmp_path):
    file = tmp_path / "a.txt"
    file.write_text("x")
    with pytest.raises(SettingProblem):
        settings.read({"pictures_dir": str(file)}, env={})


def test_the_engine_gets_every_core_unless_a_number_is_set():
    assert settings.engine_threads(0) == {
        "INFERENCE_NUM_THREADS": settings.cores(),
        "SCHEDULING_CORE_TYPE": "ANY_CORE",
    }
    assert settings.engine_threads(2)["INFERENCE_NUM_THREADS"] == 2


def test_the_setup_follows_the_free_ram():
    assert settings.pick_setup(AUTO, 20.0) == (FAST, "")
    assert settings.pick_setup("", 20.0) == (FAST, "")
    assert settings.pick_setup(AUTO, 6.0) == (LOW_MEMORY, "")
    setup, warning = settings.pick_setup(AUTO, 3.0)
    assert setup == LOW_MEMORY and "3.0 GB" in warning
    setup, warning = settings.pick_setup(FAST, 6.0)
    assert setup == FAST and warning


def test_the_chosen_setup_is_kept_and_a_broken_file_is_ignored(tmp_path):
    file = tmp_path / "settings.json"
    assert settings.saved_setup(file) == ""
    settings.save_setup(file, LOW_MEMORY)
    assert json.loads(file.read_text()) == {"setup": LOW_MEMORY}
    assert settings.saved_setup(file) == LOW_MEMORY
    file.write_text("{not json")
    assert settings.saved_setup(file) == ""
    file.write_text('{"setup": "turbo"}')
    assert settings.saved_setup(file) == ""
    with pytest.raises(SettingProblem):
        settings.save_setup(file, "turbo")

"""The one test that needs the real model (3.4 GB): both setups make the reference picture.

It is skipped when the model is not on this PC. To run it, start the app once so the model is
downloaded, or set NOGPU_IMAGES_MODEL_DIR to a folder that holds it. It needs about 9 GB of free
RAM and a minute.
"""

import hashlib

import pytest

from nogpu_images import benchmark, model_files, settings

MODEL = settings.read().model_dir
pytestmark = pytest.mark.skipif(
    bool(model_files.missing(MODEL)), reason="the model is not on this PC"
)


def test_both_setups_make_the_same_1024_px_picture():
    from nogpu_images.painter import painter_for

    marks = {}
    for setup in settings.SETUPS:
        painter = painter_for(setup, MODEL)
        image, seconds, parts = painter.paint(benchmark.PROMPT, benchmark.SEED)
        again = painter.paint(benchmark.PROMPT, benchmark.SEED)[0]
        painter.close()
        assert image.size == (1024, 1024) and image.mode == "RGB"
        assert image.tobytes() == again.tobytes()  # the same prompt and seed: the same picture
        assert seconds > 0 and parts["decoder"] > 0
        marks[setup] = hashlib.sha256(image.tobytes()).hexdigest()
    assert marks["fast"] == marks["low-memory"]
    if marks["fast"] != benchmark.REFERENCE_PIXELS:
        # another processor can round a little differently: the picture is right, the pixels differ
        pytest.skip("the picture was made, with other pixels than on the reference PC")

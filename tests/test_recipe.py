"""The recipe's own arithmetic, with a made-up model in place of the real one."""

import hashlib

import numpy as np

from nogpu_images import recipe

# the text in front of every prompt: one changed byte (a line end, a space) changes every picture
INSTRUCTION_SHA256 = "48290080bb4fd4a264bdc81d0647ac0221359a36506e2b3e954616d6cb48c3da"


def test_the_prompt_instruction_is_byte_for_byte_the_original():
    text = recipe.instruction()
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == INSTRUCTION_SHA256
    assert text.endswith("User Prompt: ") and "\r" not in text


def test_a_seed_always_gives_the_same_noise():
    first, again, other = recipe.noise_for(2), recipe.noise_for(2), recipe.noise_for(3)
    assert first.shape == (3, 1, 32, 32, 32) and first.dtype == np.float32
    assert np.array_equal(first, again) and not np.array_equal(first, other)


def test_two_steps_call_the_main_model_twice_and_give_a_mosaic():
    calls = []

    def main(**inputs):
        calls.append(inputs)
        return np.zeros(recipe.SHAPE, np.float32)

    mosaic = recipe.steps(main, "meaning", "mask", recipe.noise_for(1))
    assert len(calls) == 2
    assert calls[0]["encoder_hidden_states"] == "meaning" and calls[0]["guidance"] == [0.45]
    assert mosaic.shape == tuple(recipe.SHAPE) and mosaic.dtype == np.float32
    assert np.isfinite(mosaic).all()


def test_pixels_are_whole_numbers_from_0_to_255():
    picture = np.stack([np.full((3, 4, 4), -5.0), np.full((3, 4, 4), 9.0)])
    assert recipe.to_pixels(picture).tolist() == np.zeros((4, 4, 3), int).tolist()
    assert recipe.to_pixels(picture[1:]).max() == 255
    assert recipe.to_pixels(np.zeros((1, 3, 2, 2))).tolist() == np.full((2, 2, 3), 128).tolist()

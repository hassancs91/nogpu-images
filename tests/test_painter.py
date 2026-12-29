"""The two setups, with made-up parts: which part is loaded when, and that both give one picture."""

import numpy as np
import pytest

from nogpu_images import painter, recipe


@pytest.fixture
def parts(monkeypatch):
    """Stand-ins for the model's parts that write down every loading and every use."""
    seen = []

    class Core:
        def set_property(self, device, wanted):
            seen.append(("threads", wanted["INFERENCE_NUM_THREADS"]))

    def read_prompt(reader, tokenizer, keep, prompt):
        seen.append(("read", prompt))
        return np.full((1, 300, 4), float(len(prompt))), np.ones((1, 300))

    def read_prompt_once(model, prompt, spent=None):
        seen.append(("load reader", "release reader"))
        return read_prompt(None, None, None, prompt)

    def loader(name):
        def load(model, *more):
            seen.append(("load", name))
            if name == "decoder":
                return lambda latent_sample: np.tile(latent_sample[:, :3], (1, 1, 2, 2))
            return lambda **inputs: inputs["hidden_states"] * inputs["encoder_hidden_states"].mean()

        return load

    monkeypatch.setattr(recipe, "CORE", Core())
    monkeypatch.setattr(recipe, "prompt_tools", lambda model: (None, {}, []))
    monkeypatch.setattr(recipe, "prompt_reader", loader("reader"))
    monkeypatch.setattr(recipe, "main_model", loader("main"))
    monkeypatch.setattr(recipe, "decoder", loader("decoder"))
    monkeypatch.setattr(recipe, "read_prompt", read_prompt)
    monkeypatch.setattr(recipe, "read_prompt_once", read_prompt_once)
    return seen


def test_fast_loads_everything_once_and_reads_the_prompt_every_time(parts):
    fast = painter.painter_for("fast", "model", threads=3)
    assert parts == [("threads", 3), ("load", "reader"), ("load", "main"), ("load", "decoder")]
    del parts[:]
    image, seconds, spent = fast.paint("a cat", 1)
    fast.paint("a cat", 1)
    assert parts == [("read", "a cat"), ("read", "a cat")]
    assert image.size == (64, 64) and seconds >= 0 and set(spent) == set(fast.spent)


def test_low_memory_reads_a_prompt_once_with_the_other_parts_out_of_ram(parts):
    low = painter.painter_for("low-memory", "model")
    assert parts == [("threads", painter.engine_threads(0)["INFERENCE_NUM_THREADS"])]
    del parts[:]
    stages = []
    low.paint("a cat", 1, lambda stage, grid: stages.append(stage))
    new_prompt = [("load reader", "release reader"), ("read", "a cat")]
    new_prompt += [("load", "main"), ("load", "decoder")]
    assert parts == new_prompt
    assert stages[0] == "Reading the prompt" and stages[-1] == "Building the pixels"
    del parts[:]
    low.paint("  A Cat ", 2)  # the same prompt to the model: nothing is loaded or read again
    assert parts == []
    low.paint("a dog", 2)
    assert parts == [("load reader", "release reader"), ("read", "a dog"), *new_prompt[2:]]


def test_both_setups_give_the_same_picture(parts):
    fast, low = painter.painter_for("fast", "m"), painter.painter_for("low-memory", "m")
    first, second = fast.paint("a cat", 5)[0], low.paint("a cat", 5)[0]
    assert first.tobytes() == second.tobytes()
    assert first.tobytes() != fast.paint("a cat", 6)[0].tobytes()


def test_a_failed_reading_is_not_remembered(parts, monkeypatch):
    low = painter.painter_for("low-memory", "model")
    low.paint("a cat", 1)

    def broken(model, prompt, spent=None):
        raise MemoryError

    monkeypatch.setattr(recipe, "read_prompt_once", broken)
    with pytest.raises(MemoryError):
        low.paint("a dog", 1)
    assert low.read is None and low.main is None

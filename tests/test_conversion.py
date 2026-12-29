"""The conversion scripts, without their heavy packages and without the model."""

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from conversion import common, convert, decoder_8bit, decoder_examples

ROOT = Path(__file__).resolve().parent.parent
HEAVY = ("optimum", "nncf", "torch", "diffusers", "transformers")


@pytest.mark.parametrize("script", [convert, decoder_examples, decoder_8bit])
def test_help_is_shown_without_the_heavy_packages(script, capsys):
    with pytest.raises(SystemExit) as stop:
        script.arguments(["--help"])
    assert stop.value.code == 0
    assert "Step" in capsys.readouterr().out
    assert not any(name in sys.modules for name in ("optimum", "nncf", "torch"))


def test_the_apps_own_requirements_do_not_name_the_conversions_packages():
    for name in ("requirements.in", "requirements.txt"):
        lines = (ROOT / name).read_text(encoding="utf-8").lower().splitlines()
        packages = {line.split("==")[0].strip() for line in lines if "==" in line}
        assert not packages & {*HEAVY, "optimum-intel"}, name
    own = (ROOT / "conversion/requirements.txt").read_text(encoding="utf-8")
    for pinned in ("optimum-intel==2.4.1", "nncf==3.5.0", "openvino==2026.5.1", "torch==2.15.0"):
        assert pinned in own.splitlines()


def test_32_different_prompts_and_a_latent_cut_in_its_four_quarters():
    assert len(decoder_examples.PROMPTS) == len(set(decoder_examples.PROMPTS)) == 32
    examples = np.arange(2 * 3 * 4 * 4, dtype=np.float32).reshape(2, 3, 4, 4)
    pieces = decoder_8bit.quarters(examples)
    assert len(pieces) == 8 and all(piece.shape == (1, 3, 2, 2) for piece in pieces)
    assert pieces[0][0, 0].tolist() == [[0, 1], [4, 5]]  # top left
    assert pieces[1][0, 0].tolist() == [[2, 3], [6, 7]]  # top right
    assert pieces[2][0, 0].tolist() == [[8, 9], [12, 13]]  # bottom left
    assert np.array_equal(pieces[7][0], examples[1, :, 2:, 2:])


def test_the_examples_use_the_apps_recipe_and_let_the_reader_go_first():
    seen = []

    class Recipe:
        def prompt_tools(self, model):
            return "tokenizer", "sizes", "keep"

        def prompt_reader(self, model, sizes):
            seen.append("reader")
            return "reader"

        def read_prompt(self, reader, tokenizer, keep, prompt):
            seen.append(prompt)
            return prompt, "mask"

        def main_model(self, model):
            seen.append("main")
            return "main"

        def noise_for(self, seed):
            return seed

        def steps(self, main, meaning, mask, noise):
            seen.append(noise)
            return np.full((1, 32, 32, 32), noise, np.float32)

    made = decoder_examples.make("model", Recipe(), np)
    assert seen[:33] == ["reader", *decoder_examples.PROMPTS] and seen[33] == "main"
    assert seen[34:] == list(range(1000, 1032))
    assert made.shape == (32, 32, 32, 32) and made[31, 0, 0, 0] == 1031


def test_a_wrong_source_or_a_target_that_exists_is_refused_and_nothing_is_written(tmp_path, capsys):
    target = tmp_path / "target"
    with pytest.raises(SystemExit) as stop:
        convert.main(["--source", str(tmp_path), "--target", str(target)])
    assert stop.value.code == 2 and "not the official download" in capsys.readouterr().err
    (tmp_path / "model_index.json").write_text("{}", encoding="utf-8")
    target.mkdir()
    with pytest.raises(SystemExit) as stop:
        convert.main(["--source", str(tmp_path), "--target", str(target)])
    assert stop.value.code == 2 and "nothing is overwritten" in capsys.readouterr().err
    with pytest.raises(SystemExit) as stop:
        decoder_examples.main(["--model", str(tmp_path), "--out", str(tmp_path / "e.npy")])
    assert stop.value.code == 2 and "step 1" in capsys.readouterr().err
    with pytest.raises(SystemExit) as stop:
        decoder_8bit.main(["--model", str(tmp_path), "--examples", str(tmp_path / "e.npy")])
    assert stop.value.code == 2 and "step 1" in capsys.readouterr().err
    assert sorted(path.name for path in tmp_path.iterdir()) == ["model_index.json", "target"]


def fake_optimum(monkeypatch, pipeline):
    """Stand-ins for the two optimum-intel modules the first step imports."""
    intel = types.ModuleType("optimum.intel")
    intel.OVWeightQuantizationConfig = lambda bits: {"bits": bits}
    intel.OVPipelineQuantizationConfig = lambda parts: parts
    diffusion = types.ModuleType("optimum.intel.openvino.modeling_diffusion")
    diffusion.OVSanaSprintPipeline = pipeline
    monkeypatch.setitem(sys.modules, "optimum", types.ModuleType("optimum"))
    monkeypatch.setitem(sys.modules, "optimum.intel", intel)
    monkeypatch.setitem(sys.modules, "optimum.intel.openvino", types.ModuleType("openvino"))
    monkeypatch.setitem(sys.modules, "optimum.intel.openvino.modeling_diffusion", diffusion)


def test_the_first_step_asks_for_8_bit_weights_in_two_parts_and_writes_a_whole_folder(
    tmp_path, monkeypatch
):
    asked = {}

    class Pipeline:
        @classmethod
        def from_pretrained(cls, source, **settings):
            asked.update(settings, source=source)
            return cls()

        def save_pretrained(self, folder):
            assert folder.name == "made.part"  # not under its real name until it is whole
            (folder / "transformer").mkdir(parents=True)
            (folder / "transformer/openvino_model.bin").write_bytes(b"weights")

    fake_optimum(monkeypatch, Pipeline)
    source = tmp_path / "official"
    source.mkdir()
    (source / "model_index.json").write_text("{}", encoding="utf-8")
    assert convert.main(["--source", str(source), "--target", str(tmp_path / "made")]) == 0
    assert asked["quantization_config"] == {
        "text_encoder": {"bits": 8},
        "transformer": {"bits": 8},
    }
    assert asked["export"] is True and asked["compile"] is False and asked["source"] == source
    assert (tmp_path / "made/transformer/openvino_model.bin").read_bytes() == b"weights"
    assert not (tmp_path / "made.part").exists()


def test_a_failed_export_leaves_no_folder_and_says_one_plain_line(tmp_path, monkeypatch, capsys):
    class Pipeline:
        @classmethod
        def from_pretrained(cls, source, **settings):
            return cls()

        def save_pretrained(self, folder):
            folder.mkdir()
            (folder / "half.bin").write_bytes(b"half")
            raise RuntimeError("Exception from allocator.cpp:\nbad allocation")

    fake_optimum(monkeypatch, Pipeline)
    (tmp_path / "model_index.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as stop:
        convert.main(["--source", str(tmp_path), "--target", str(tmp_path / "made")])
    said = capsys.readouterr().err
    assert stop.value.code == 1
    assert "nothing was kept: bad allocation" in said and "ran out of memory" in said
    assert "Traceback" not in said
    assert not (tmp_path / "made").exists() and not (tmp_path / "made.part").exists()
    assert "RuntimeError" in (tmp_path / "made.error.txt").read_text(encoding="utf-8")


def test_without_its_packages_a_step_says_how_to_install_them(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "nncf", None)  # importing it now fails, as when it is missing
    decoder = tmp_path / "vae_decoder"
    decoder.mkdir()
    (decoder / "openvino_model.xml").write_text("<net/>", encoding="utf-8")
    (decoder / "config.json").write_text("{}", encoding="utf-8")
    examples = tmp_path / "examples.npy"
    np.save(examples, np.zeros((1, 32, 32, 32), np.float32))
    with pytest.raises(SystemExit) as stop:
        decoder_8bit.main(["--model", str(tmp_path), "--examples", str(examples)])
    assert stop.value.code == 2
    assert capsys.readouterr().err.strip() == common.MISSING
    assert not (tmp_path / "vae_decoder_8bit_sums").exists()

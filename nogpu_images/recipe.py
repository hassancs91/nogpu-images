"""The Sana-Sprint recipe on OpenVINO alone: prepare a prompt, do the two steps.

It follows the SanaSprintPipeline and the SCMScheduler of the diffusers library (Apache 2.0),
written again with numpy so the app needs neither diffusers nor torch.
"""

import functools
import gc
import time
from pathlib import Path

import numpy as np
import openvino
from tokenizers import Tokenizer

WORDS = 300  # prompt positions the main model was trained with
SIGMA = 0.5  # the model's own scale for the mosaic (scheduler: sigma_data)
GUIDANCE = 4.5 * 0.1  # how strongly it follows the prompt, times the model's own scale
MOMENTS = (1.5708, 1.3, 0.0)  # the two steps go from pure noise (a quarter turn) down to 0
DECODER_SCALE = 0.41407  # the decoder's own scale (vae: scaling_factor)
SHAPE = [1, 32, 32, 32]  # the mosaic of a 1024 px picture
DECODER = "vae_decoder_8bit_sums"
CORE = openvino.Core()


@functools.cache
def instruction():
    """The text Sana puts in front of every prompt. One changed byte changes the picture."""
    return Path(__file__).with_name("prompt_instruction.txt").read_text(encoding="utf-8")


def part(folder, sizes, spent=None, kind=""):
    """Read one part of the model, prepare it for the CPU at fixed sizes, return its call."""
    model = CORE.read_model(Path(folder) / "openvino_model.xml")
    model.reshape(sizes)
    request = CORE.compile_model(model, "CPU").create_infer_request()
    types = {i.any_name: i.element_type.to_dtype() for i in model.inputs}

    def call(**inputs):
        start = time.perf_counter()
        given = {name: np.asarray(value, types[name]) for name, value in inputs.items()}
        result = request.infer(given)[0]
        if spent is not None:
            spent[kind].append(time.perf_counter() - start)
        return result

    return call


def prompt_tools(model):
    """The tokenizer set for this model, the sizes of the prompt reader's inputs, and the
    positions of its answer that the main model wants (the first and the last 299)."""
    tokenizer = Tokenizer.from_file(str(Path(model) / "tokenizer/tokenizer.json"))
    length = len(tokenizer.encode(instruction()).ids) + WORDS - 2
    tokenizer.enable_truncation(max_length=length)
    pad = tokenizer.token_to_id("<pad>")
    tokenizer.enable_padding(length=length, pad_id=pad, pad_token="<pad>", direction="right")
    sizes = {"input_ids": [1, length], "attention_mask": [1, length]}
    keep = [0, *range(length - WORDS + 1, length)]
    return tokenizer, sizes, keep


def prompt_reader(model, sizes, spent=None, kind="prompt reader"):
    """The part that reads a prompt (the largest part: 2.6 GB)."""
    return part(Path(model) / "text_encoder", sizes, spent, kind)


def read_prompt(reader, tokenizer, keep, prompt):
    """One prompt as the numbers the main model understands: (meaning, mask)."""
    found = tokenizer.encode(instruction() + prompt.lower().strip())
    mask = np.array([found.attention_mask])
    meaning = reader(input_ids=np.array([found.ids]), attention_mask=mask)
    return meaning[:, keep].copy(), mask[:, keep]


def read_prompt_once(model, prompt, spent=None):
    """Load the prompt reader, read one prompt, and let the reader leave RAM before the return."""
    tokenizer, sizes, keep = prompt_tools(model)
    reader = prompt_reader(model, sizes, spent)
    meaning, mask = read_prompt(reader, tokenizer, keep, prompt)
    del reader  # the prompt reader leaves RAM here
    gc.collect()
    return meaning, mask


def main_model(model, spent=None):
    """The part that does the steps."""
    sizes = {
        "hidden_states": SHAPE,
        "encoder_hidden_states": [1, WORDS, 2304],
        "timestep": [1],
        "guidance": [1],
        "encoder_attention_mask": [1, WORDS],
    }
    return part(Path(model) / "transformer", sizes, spent, "step")


def decoder(model, spent=None):
    """The part that turns the finished mosaic into pixels."""
    return part(Path(model) / DECODER, {"latent_sample": SHAPE}, spent, "decoder")


def noise_for(seed):
    """The starting noise of a seed: the same seed gives the same noise."""
    return np.random.default_rng(seed).standard_normal([3, *SHAPE], dtype=np.float32)


def steps(main, meaning, mask, noise, moments=MOMENTS):
    """The cleaning passes, from noise to the finished mosaic (as the decoder wants it)."""
    mosaic = noise[0] * SIGMA
    for number, (now, then) in enumerate(zip(moments, moments[1:], strict=False)):
        now, then = np.float32(now), np.float32(then)
        share = np.sin(now) / (np.cos(now) + np.sin(now))
        norm = np.sqrt(share**2 + (1 - share) ** 2)
        given = mosaic / SIGMA * norm
        answer = main(
            hidden_states=given,
            encoder_hidden_states=meaning,
            encoder_attention_mask=mask,
            guidance=[GUIDANCE],
            timestep=[share],
        )
        change = ((1 - 2 * share) * given + (1 - 2 * share + 2 * share**2) * answer) / norm
        clean = np.cos(now) * mosaic - np.sin(now) * (change * SIGMA)
        mosaic = np.cos(then) * clean + np.sin(then) * (noise[number + 1] * SIGMA)
    return (clean / SIGMA / DECODER_SCALE).astype(np.float32)


def to_pixels(picture):
    """The decoder's answer as a 1024 x 1024 x 3 array of whole numbers, 0 to 255."""
    pixels = (picture[0].transpose(1, 2, 0) / 2 + 0.5).clip(0, 1) * 255
    return pixels.round().astype("uint8")

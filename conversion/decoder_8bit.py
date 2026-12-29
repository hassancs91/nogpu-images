"""Step 3: rebuild the decoder so that it calculates in 8 bits.

  python -m conversion.decoder_8bit --model <the folder of step 1> --examples <file of step 2>
                                    [--target <new folder>]

NNCF studies the example latents and rebuilds the decoder of step 1 (vae_decoder) with 8-bit
layers. The examples are studied in quarters (128 pieces of 16 x 16 cells): on whole latents
the study asked for more RAM than a 32 GB PC had. The ordinary decoder is not touched; the
new one goes beside it as vae_decoder_8bit_sums. Exit code: 0 done, 1 failed, 2 refused.
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

from .common import MISSING, new_place, refuse, whole

SOURCE = "vae_decoder"
RESULT = "vae_decoder_8bit_sums"


def arguments(given=None):
    parser = argparse.ArgumentParser(
        prog="python -m conversion.decoder_8bit",
        description="Step 3: rebuild the decoder so that it calculates in 8 bits.",
    )
    parser.add_argument("--model", type=Path, required=True, help="the folder made by step 1")
    parser.add_argument("--examples", type=Path, required=True, help="the .npy file of step 2")
    parser.add_argument(
        "--target",
        type=Path,
        help=f"the folder to make; it must not be there yet (default: {RESULT} in the model)",
    )
    return parser.parse_args(given)


def quarters(examples):
    """Each latent cut in its four quarters, in reading order: top left, top right, then the
    bottom two. Each piece keeps a leading 1, as the decoder wants it."""
    half = examples.shape[2] // 2
    return [
        examples[number : number + 1, :, row : row + half, column : column + half].copy()
        for number in range(len(examples))
        for row in (0, half)
        for column in (0, half)
    ]


def main(given=None):
    args = arguments(given)
    model = args.model.resolve()
    decoder = model / SOURCE
    if not (decoder / "openvino_model.xml").is_file() or not (decoder / "config.json").is_file():
        refuse(f"Not a folder made by step 1 (no ordinary decoder, {SOURCE}, in it): {model}")
    if not args.examples.is_file():
        refuse(f"The examples file of step 2 is not there: {args.examples}")
    target = new_place(args.target or model / RESULT, "The 8-bit decoder")
    try:
        import nncf
        import numpy as np
        import openvino
    except ImportError:
        refuse(MISSING)
    try:
        examples = np.load(args.examples, allow_pickle=False)
    except (OSError, ValueError):
        refuse(f"The examples file cannot be read as a .npy file: {args.examples}")
    if examples.ndim != 4 or examples.shape[1:] != (32, 32, 32) or examples.dtype != np.float32:
        refuse(f"These are not the latents of step 2 (shape {examples.shape}): {args.examples}")
    start = time.perf_counter()
    with whole(target) as part:
        full = openvino.Core().read_model(decoder / "openvino_model.xml")
        pieces = quarters(examples)
        small = nncf.quantize(full, nncf.Dataset(pieces), subset_size=len(pieces))
        part.mkdir()
        openvino.save_model(small, part / "openvino_model.xml")
        shutil.copy(decoder / "config.json", part / "config.json")
    size = (target / "openvino_model.bin").stat().st_size / 1e9
    print(f"built in {time.perf_counter() - start:.0f} s: {target}, {size:.2f} GB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

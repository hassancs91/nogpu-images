"""Step 2: the 32 example latents that the 8-bit decoder is built from.

  python -m conversion.decoder_examples --model <the folder of step 1> --out <new file.npy>

For each of 32 prompts it reads the prompt and runs the two steps of the main model, with the
app's own recipe (nogpu_images/recipe.py), and keeps the latent the decoder would get (the
app's code calls it a mosaic): 32 latents of 32 channels and 32 x 32 cells. No picture is
made. The prompts and the seeds (1000 to 1031) are fixed. Exit code: 0 done, 1 failed, 2 refused.
"""

import argparse
import gc
import sys
from pathlib import Path

from .common import MISSING, new_place, refuse, whole

FIRST_SEED = 1000
NEEDED = (
    "text_encoder/openvino_model.xml",
    "transformer/openvino_model.xml",
    "tokenizer/tokenizer.json",
)
# varied on purpose: faces, skin, sky, night, flat colour, fine texture, text, drawing styles
PROMPTS = (
    "Portrait of an old fisherman with a grey beard, weathered skin, soft window light",
    "A young woman laughing in a sunlit kitchen, freckles, shallow depth of field, photograph",
    "A child in a yellow raincoat jumping in a puddle, overcast street, photograph",
    "Snowy mountain range under a clear blue sky, wide landscape, midday",
    "A calm lake at dusk with pink and orange clouds reflected in the water",
    "Dense fog over a pine forest at dawn, muted colours",
    "City street at night in the rain, neon signs reflected on wet asphalt",
    "The Milky Way over a desert with a lone tree, long exposure",
    "A candle on a wooden table in a dark room, warm glow",
    "A red sports car on a white studio background, product photograph",
    "A glass of orange juice with ice on a marble counter, bright morning light",
    "Close-up of a green tree frog on a wet leaf, macro photograph",
    "A tabby cat asleep on a knitted blanket, detailed fur",
    "A golden retriever running on a beach, splashing water, action shot",
    "A bowl of ramen with egg and spring onions, top view, steam",
    "A slice of chocolate cake on a blue plate, cafe table",
    "A modern living room with a grey sofa, large windows and plants, interior photograph",
    "A cobblestone alley in an old European town, flower boxes, afternoon sun",
    "An abandoned factory hall with broken windows, shafts of light, dust",
    "A lighthouse on a cliff during a storm, huge waves, dramatic sky",
    "A field of sunflowers under a bright summer sky",
    "Autumn forest path covered in red and yellow leaves",
    "A coral reef with colourful fish, clear turquoise water",
    "A hot air balloon over green hills at sunrise",
    "Flat vector illustration of a rocket launching, simple shapes, pastel colours",
    "Watercolour painting of a small harbour with fishing boats",
    "Pencil sketch of a horse's head on white paper",
    "A 3D render of a small robot holding a flower, soft studio light",
    "A shop window with a neon sign that says OPEN, evening",
    "A chalkboard with the words HELLO WORLD written in white chalk",
    "A plain smooth gradient sky from deep blue to pale yellow, minimal",
    "Black and white photograph of a violin on sheet music",
)


def arguments(given=None):
    parser = argparse.ArgumentParser(
        prog="python -m conversion.decoder_examples",
        description="Step 2: make the 32 example latents for the 8-bit decoder.",
    )
    parser.add_argument("--model", type=Path, required=True, help="the folder made by step 1")
    parser.add_argument(
        "--out", type=Path, required=True, help="the .npy file to make; it must not be there yet"
    )
    return parser.parse_args(given)


def make(model, recipe, np):
    """The 32 latents, in the order of the prompts. The prompt reader (the largest part)
    reads every prompt first and leaves RAM before the main model is loaded."""
    tokenizer, sizes, keep = recipe.prompt_tools(model)
    reader = recipe.prompt_reader(model, sizes)
    read = [recipe.read_prompt(reader, tokenizer, keep, prompt) for prompt in PROMPTS]
    del reader
    gc.collect()
    main = recipe.main_model(model)
    made = []
    for number, (meaning, mask) in enumerate(read):
        made.append(recipe.steps(main, meaning, mask, recipe.noise_for(FIRST_SEED + number)))
        print(f"latent {number + 1} of {len(read)}", flush=True)
    return np.concatenate(made)


def main(given=None):
    args = arguments(given)
    model = args.model.resolve()
    missing = [name for name in NEEDED if not (model / name).is_file()]
    if missing:
        refuse(f"Not a folder made by step 1 (no {missing[0]} in it): {model}")
    if args.out.suffix != ".npy":
        refuse(f"The file for the examples must end in .npy: {args.out}")
    out = new_place(args.out, "The file for the examples")
    try:
        import numpy as np

        from nogpu_images import recipe
    except ImportError:
        refuse(MISSING)
    with whole(out) as part, part.open("wb") as file:
        np.save(file, make(model, recipe, np))
    print(f"{len(PROMPTS)} example latents saved: {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

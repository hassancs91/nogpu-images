"""The two setups that make a picture: Fast keeps every part loaded, Low memory never holds the prompt
reader together with the other two.

Both give the same pixels for the same prompt and seed. They differ in RAM and in waiting:
  FastPainter       all three parts stay in RAM; every picture reads its prompt again
  LowMemoryPainter  the prompt reader is loaded only to read a new prompt, with the other two
                    parts out of RAM; a second picture of the same prompt skips that reading
"""

import gc
import time

from PIL import Image

from . import recipe
from .settings import FAST, LOW_MEMORY, engine_threads


def nobody(stage, grid):
    """The default listener of paint(): nothing hears the stages."""


class FastPainter:
    """The three parts, loaded once and kept in RAM (about 7.6 GB)."""

    name = FAST

    def __init__(self, model, threads=0):
        recipe.CORE.set_property("CPU", engine_threads(threads))
        self.spent = {"prompt reader": [], "step": [], "decoder": []}
        self.tokenizer, sizes, self.keep = recipe.prompt_tools(model)
        self.reader = recipe.prompt_reader(model, sizes, self.spent)
        self.main = recipe.main_model(model, self.spent)
        self.decoder = recipe.decoder(model, self.spent)

    def paint(self, prompt, seed, tell=nobody):
        """One picture from the beginning: (image, seconds, seconds of each part).

        tell() hears each stage as it starts, with the grid the model is working on.
        """
        for times in self.spent.values():
            times.clear()
        start = time.perf_counter()
        noise = recipe.noise_for(seed)
        tell("Reading the prompt", noise[0][0])
        meaning, mask = recipe.read_prompt(self.reader, self.tokenizer, self.keep, prompt)
        tell("Removing the noise", noise[0][0])
        mosaic = recipe.steps(self.main, meaning, mask, noise)
        tell("Building the pixels", mosaic[0])
        image = Image.fromarray(recipe.to_pixels(self.decoder(latent_sample=mosaic)))
        seconds = time.perf_counter() - start
        return image, seconds, {name: round(sum(t), 2) for name, t in self.spent.items()}

    def close(self):
        self.reader = self.main = self.decoder = None
        gc.collect()


class LowMemoryPainter:
    """The prompt reader never in RAM with the other two parts (4.4 to 4.7 GB at the most)."""

    name = LOW_MEMORY

    def __init__(self, model, threads=0):
        recipe.CORE.set_property("CPU", engine_threads(threads))
        self.model = model
        self.spent = {"prompt reader": [], "step": [], "decoder": []}
        self.read, self.meaning, self.mask = None, None, None  # the last prompt, as read
        self.main = self.decoder = None

    def paint(self, prompt, seed, tell=nobody):
        """One picture: (image, seconds, seconds of each part). A new prompt costs the loading
        of the prompt reader and then of the other two parts; the same prompt again does not."""
        for times in self.spent.values():
            times.clear()
        start = time.perf_counter()
        noise = recipe.noise_for(seed)
        text = prompt.lower().strip()
        if text != self.read:
            tell("Reading the prompt", noise[0][0])
            self.read = None
            self.main = self.decoder = None  # they leave RAM before the prompt reader comes
            gc.collect()
            self.meaning, self.mask = recipe.read_prompt_once(self.model, prompt, self.spent)
            self.read = text
        if self.main is None:
            tell("Getting the model ready", noise[0][0])
            self.main = recipe.main_model(self.model, self.spent)
            self.decoder = recipe.decoder(self.model, self.spent)
        tell("Removing the noise", noise[0][0])
        mosaic = recipe.steps(self.main, self.meaning, self.mask, noise)
        tell("Building the pixels", mosaic[0])
        image = Image.fromarray(recipe.to_pixels(self.decoder(latent_sample=mosaic)))
        seconds = time.perf_counter() - start
        return image, seconds, {name: round(sum(t), 2) for name, t in self.spent.items()}

    def close(self):
        self.main = self.decoder = None
        gc.collect()


def painter_for(setup, model, threads=0):
    """The painter of a setup, loaded."""
    return FastPainter(model, threads) if setup == FAST else LowMemoryPainter(model, threads)

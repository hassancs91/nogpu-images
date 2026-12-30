# Other people's work used by NoGPU Images

NoGPU Images is under the MIT licence (see `LICENSE`). It stands on the work below. Each piece keeps its own licence. None of these projects made, approved or endorses this app.

## Inside this repo

| What | From | Licence |
|---|---|---|
| `nogpu_images/prompt_instruction.txt`: the text put in front of every prompt, unchanged | [NVlabs/Sana](https://github.com/NVlabs/Sana), Copyright 2024 Nvidia | Apache 2.0, text in `licenses/Apache-2.0.txt` |
| `nogpu_images/recipe.py`: our own code. It follows the steps of `SanaSprintPipeline` and `SCMScheduler` | [diffusers](https://github.com/huggingface/diffusers), by Hugging Face | Apache 2.0, text in `licenses/Apache-2.0.txt` |
| `nogpu_images/fonts/archivo.woff2` | [Archivo](https://github.com/Omnibus-Type/Archivo), Copyright 2020 The Archivo Project Authors | SIL Open Font License 1.1, text in `nogpu_images/fonts/archivo-OFL.txt` |
| `nogpu_images/fonts/plex-mono.woff2` | [IBM Plex Mono](https://github.com/IBM/plex) Medium, IBM's own file, unchanged, Copyright 2017 IBM Corp. with Reserved Font Name "Plex" | SIL Open Font License 1.1, text in `nogpu_images/fonts/plex-mono-OFL.txt` |
| `nogpu_images/fonts/newsreader-display.woff2` | [Newsreader](https://github.com/productiontype/Newsreader), Copyright 2020 The Newsreader Project Authors | SIL Open Font License 1.1, text in `nogpu_images/fonts/newsreader-OFL.txt` |
| `nogpu_images/fonts/schibsted.woff2` | [Schibsted Grotesk](https://github.com/schibsted/schibsted-grotesk), Copyright 2023 The Schibsted-Grotesk Project Authors | SIL Open Font License 1.1, text in `nogpu_images/fonts/schibsted-grotesk-OFL.txt` |

## The model, downloaded at the first start (not in this repo)

The files come from https://huggingface.co/hassancs91/sana-sprint-0.6b-openvino-int8. They are a conversion of the models below: OpenVINO form, 8-bit weights, and the decoder rebuilt to calculate in 8 bits. The licence texts and notices are on that page and are downloaded with the files.

| Part | Original | Made by | Licence |
|---|---|---|---|
| Main model (`transformer`) | [Sana-Sprint 0.6B](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers) | NVIDIA | Apache 2.0 |
| Prompt reader (`text_encoder`, `tokenizer`) | [Gemma 2 2B IT](https://huggingface.co/google/gemma-2-2b-it) | Google | [Gemma Terms of Use](https://gemma.ai/resources/terms) |
| Decoder (`vae_decoder_8bit_sums`) | [DC-AE f32c32 SANA 1.1](https://huggingface.co/mit-han-lab/dc-ae-f32c32-sana-1.1-diffusers) | MIT Han Lab | MIT on its page; its code is Apache 2.0 |

Gemma is provided under and subject to the Gemma Terms of Use found at gemma.ai/resources/terms

The prompt reader is a modified Gemma model. By downloading or using it you agree to the Gemma Terms of Use, including the use restrictions of its section 3.2 and the [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy).

## Installed by the setup (not in this repo)

`requirements.txt` names each package with its exact version. Each is downloaded from [PyPI](https://pypi.org) under its own licence, as its package states it:

| Package | What it is here | Licence |
|---|---|---|
| openvino 2026.5.1 | the engine that does the calculating, by Intel | Apache-2.0 |
| numpy 2.5.5 | arrays and arithmetic | BSD-3-Clause (with parts under 0BSD, MIT, Zlib, CC0-1.0) |
| pillow 13.0.0 | saves the pictures | MIT-CMU |
| tokenizers 0.22.2 | turns the prompt into numbers, by Hugging Face | Apache-2.0 |
| psutil 7.2.2 | reads the CPU and RAM in use | BSD-3-Clause |
| huggingface-hub 1.33.0 | downloads the model | Apache-2.0 |
| hf-xet 1.8.2 | used by huggingface-hub | Apache-2.0 |
| httpx 0.29.0, httpcore 1.0.9, click 8.5.1, fsspec 2026.9.0, idna 3.22 | used by huggingface-hub | BSD-3-Clause |
| anyio 4.16.0, filelock 4.7.0, h11 0.16.0, pyyaml 6.0.5 | used by huggingface-hub | MIT |
| certifi 2026.11.20 | used by huggingface-hub | MPL-2.0 |
| tqdm 4.70.2 | the download's progress bar | MPL-2.0 AND MIT |
| packaging 26.4 | used by openvino and huggingface-hub | Apache-2.0 OR BSD-2-Clause |
| typing-extensions 4.16.0 | used by huggingface-hub | PSF-2.0 |
| colorama 0.4.6 (Windows only) | used by tqdm and click | BSD-3-Clause |

On Windows, `setup-and-run.cmd` also downloads into this folder:

| What | From | Licence |
|---|---|---|
| uv 0.13.13, which installs Python and the packages | [astral-sh/uv](https://github.com/astral-sh/uv) | Apache-2.0 OR MIT |
| Python 3.13 | [python-build-standalone](https://github.com/astral-sh/python-build-standalone), a build of [CPython](https://www.python.org) | PSF-2.0 for Python; its `LICENSE.txt` lists the parts built in |

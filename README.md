<h1 align="center">NoGPU Images</h1>

<p align="center"><b>Make 1024 x 1024 AI pictures on your processor. No graphics card needed.</b></p>

<p align="center">
  <a href="#install-and-start-on-windows">Install</a> ·
  <a href="#how-fast-is-it">How fast is it</a> ·
  <a href="#honest-limits">Honest limits</a> ·
  <a href="https://huggingface.co/hassancs91/sana-sprint-0.6b-openvino-int8">Model files</a> ·
  <a href="https://www.youtube.com/@onebitless">YouTube</a> ·
  <a href="#support">Support</a>
</p>

![The app: the prompt on the left, the finished pictures with their times on the right](docs/images/app.jpg)

Type a prompt in your browser, click **Generate**, and get a picture. On the desktop PC it was built on, a picture takes about **5 seconds**, with the graphics card not used. Everything runs on your own PC: your prompts and pictures are not sent anywhere.

This is the app from the first video of the channel [One Bit Less](https://www.youtube.com/@onebitless).

## What it makes

![Eight pictures: an owl, paper cut mountains, a red car, a robot, an astronaut, a frog, northern lights, a stained glass bird](docs/images/examples.jpg)

All eight were made with this app in the fast setup, between 4.1 and 4.7 seconds each, on the desktop PC described in [How fast is it](#how-fast-is-it).

## What PC it needs

- Windows 11, 64-bit, with an Intel or AMD processor. Windows 10 and Linux should work, but they are not tested.
- RAM: 16 GB for the fast setup, which holds 7.65 GB itself. The low-memory setup holds less than 5 GB itself and is made for PCs with 8 GB, but it has not been tried on a real 8 GB PC yet.
- 5 GB of free space on the drive.
- Internet for the first start only. It downloads the model (about 3.4 GB) and Python with the packages (a few hundred MB).
- No graphics card is needed. If the PC has one, the app does not use it.

How fast it is depends on your processor. The numbers we measured are in [How fast is it](#how-fast-is-it). It was measured on two PCs only, so we cannot tell you the time on yours. The app has a timing test that can.

## Install and start on Windows

1. On this page click **Code**, then **Download ZIP**. Unzip it to a simple place, for example `C:\nogpu-images`.
2. Double-click **`setup-and-run.cmd`**.

That is all. The first time, it:

- prepares itself: it downloads Python and the packages into this folder (a few minutes);
- opens the app in your browser;
- downloads the model, about 3.4 GB, from Hugging Face (the page shows how far it is).

When the page says **Ready**, type a prompt and click **Generate**.

Next time, double-click `setup-and-run.cmd` again: it starts in a few seconds.

Good to know:

- Nothing is installed in Windows. Everything stays inside this folder. To remove the app, delete the folder.
- Keep the black window open while you use the app. Close it to stop the app.
- Windows may ask before it runs a downloaded file. On "Windows protected your PC" click **More info**, then **Run anyway**. On "Open File - Security Warning" click **Run**.
- If the window says the engine could not be loaded, install the "Microsoft Visual C++ Redistributable (x64)" from Microsoft and start again. The window shows the link.
- If the internet connection drops, the download continues by itself. If you close the app, start it again: it continues where it stopped. Every file is checked when it is complete.

## Install and start on Linux (by hand, not tested)

You need Python 3.13 and `git`.

```
git clone https://github.com/hassancs91/nogpu-images.git
cd nogpu-images
python3.13 -m venv .venv
.venv/bin/pip install --no-deps --require-hashes -r requirements.txt
.venv/bin/python -m nogpu_images
```

Then open http://127.0.0.1:8188 in your browser, if it did not open by itself. The same steps work on Windows if you prefer to do it by hand (`.venv\Scripts\python`).

## Use

- **Prompt:** describe the picture. We tested English only. "Give me an idea" fills in an example.
- **Seed:** leave it empty for a new picture every time. The same prompt with the same seed gives the same picture again.
- **Generate:** or press Enter. While it works, the tile shows the model's own small grid: noise first, then the picture forming.
- Click a picture to see it large, save it, or use its prompt again.
- Every picture is also saved as a PNG in the `pictures` folder, with a list of prompts and seeds in `pictures.jsonl`.
- The two charts show the CPU and RAM that this app uses (not the whole PC).

The app answers only your own PC (`127.0.0.1`). Your prompts and pictures are not sent anywhere. It uses the internet only for the downloads of the first start.

## The two setups

![Fast: 7.65 GB and about 5 seconds. Low memory: 4.4 to 4.7 GB and 10 to 11 seconds](docs/images/setups.jpg)

You choose the setup on the page, under the prompt. The app remembers your choice.

| | Fast | Low memory |
|---|---|---|
| How it works | All three parts of the model stay in memory | The prompt reader is removed from memory before the other two parts load |
| RAM the app holds | 7.65 GB | 4.4 to 4.7 GB at the most |
| A new prompt | about 5 seconds | about 10 to 11 seconds |
| Another picture of the same prompt | about 5 seconds | about 4.5 seconds |

These times are from the desktop PC below. Why the difference: the part that reads your prompt is the largest part (2.6 GB). The low-memory setup loads it only to read a new prompt, with the other parts out of memory, and then lets it go. So a new prompt costs loading time. Another picture of the same prompt (a new seed) skips all that.

If you do not choose, the app picks **Fast** when 9 GB of RAM or more is free at the start, and **Low memory** otherwise.

Both setups use every core of the processor. To leave some cores free for other work, start the app with `--threads` (see [Settings](#settings)).

## How fast is it

All times are for one 1024 x 1024 picture, 2 steps, CPU only, with the model already loaded. They run from the prompt to the finished picture file.

**Desktop PC: Intel Core Ultra 9 285K (24 cores), 32 GB DDR5, Windows 11.** Measured on 2026-12-28 with an earlier build of this app: all 24 cores, the PC quiet, Windows on its High performance power plan. The PC has a graphics card; it was not used.

| Setup | What is timed | Time | Most RAM the app held |
|---|---|---|---|
| Fast | A new prompt each time. 10 prompts, median | 4.8 s (4.73 to 4.86) | 7.65 GB |
| Low memory | A new prompt each time. 10 prompts, median | 10.2 s (10.09 to 10.23) | 4.68 GB |
| Low memory | The same prompt again with a new seed. 10 pictures, median | 4.4 s (4.0 to 4.5 between runs) | 4.38 GB |
| Both | Cold start: from starting the program to the first picture on disk | 10.3 to 10.6 s | 4.38 or 7.65 GB, as in the rows above |

The same numbers are on the model's page on Hugging Face.

<details>
<summary>A second check, on a freshly installed copy</summary>

This repo's own check, on 2026-12-29, freshly installed: 4.6 s for a new prompt in the fast setup (4.5 to 5.2) and 11.0 s in the low-memory setup (10.6 to 13.2). It was measured on the Balanced power plan with other programs open (the virus scanner among them). For a new prompt in the low-memory setup, count on 10 to 11 seconds. The same prompt again took 4.6 s in both setups, a start of the app to the first picture 11.3 s (fast) and 12.0 s (low memory), and the app held 7.6 and 4.7 GB at the most. Each time is a median, with the lowest and the highest in brackets: of 30 new prompts, 15 repeats and 3 starts for each setup (3 runs of the timing test).

</details>

**Laptop: Intel Core i7-11800H (8 cores, from 2021), 64 GB, Windows 11.** Measured on 2026-12-27 with an earlier build of this app, 8 threads, two passes of 5 pictures.

| Setup | What is timed | Time | Most RAM the app held |
|---|---|---|---|
| Fast | A picture with its prompt, median | 11.5 to 11.6 s | 7.64 GB |
| Low memory | The same prompt again, median. A new prompt was not timed on it | 10.3 to 10.5 s | 4.36 GB |
| Both | Cold start to the first picture | about 21 s | 4.36 or 7.64 GB, as in the rows above |

This laptop ran at 95 °C during the test, and its fans have a known problem. A healthy laptop of this class may be a little faster.

<details>
<summary>What was not measured</summary>

- A real 8 GB PC. In our tests the desktop PC was limited to the memory of an 8 GB PC. This is a simulation: its 24-core processor stayed. The low-memory setup then needed about 11 seconds for a new prompt (10.8 to 12.2 s).
- A PC with 4 cores, an AMD processor, an old processor (without AVX2), Windows 10, Linux, macOS.
- The first start after a restart of the PC. It is slower, because the model files are read from the drive.
- A Raspberry Pi. In our tests a Raspberry Pi 4 made a picture only with other model files and other code (about 13 minutes at 1024 px). This app does not run on it as it is.

</details>

### Measure your own PC

Close other programs and double-click **`benchmark.cmd`** (or run `python -m nogpu_images.benchmark`). It takes a few minutes and writes the numbers to `benchmark-results/results.txt`. It sends nothing anywhere. If you share your numbers, share that file: it names the processor, the RAM and the system, and not your PC's name or your user name.

## Honest limits

![A hand with wrong fingers around a cup, and a shop sign with broken letters](docs/images/limits.jpg)

- **Hands.** Hands and fingers often come out wrong.
- **Text in pictures.** Text in a picture (a sign, a label) is weaker than with larger, slower models, and can come out as wrong letters.
- **Counting** ("three apples") is unreliable.
- One size only: 1024 x 1024. One picture at a time.
- To be fast, the last part of the model (the decoder) was rebuilt to calculate in 8 bits. It draws the same scene as the original decoder, but the pixels are measurably different (on five test prompts the mean difference was 4 to 8 on a scale of 255).
- The same prompt and seed give the same picture on the same PC. On another processor the pixels can differ a little: on the laptop it was the same scene to the eye, with different pixels.
- Tested on two PCs, both with an Intel processor and Windows 11. Everything else is untested.
- It is not the first project of its kind and does not claim to be the fastest. FastSD CPU and sana.c, for example, also make pictures on a CPU.

## How it was made

![An image model has three parts: the text encoder, the diffusion model and the decoder](docs/images/three-parts.jpg)

Short version; the video tells the whole story with every number.

- **A model that needs 2 steps.** Sana-Sprint 0.6B makes a picture in 2 steps. The other models we tried needed 4 or 8, and minutes instead of seconds.
- **Smaller files.** The model was converted to OpenVINO form with 8-bit weights: 3.4 GB on the drive. The scripts that did it are in [conversion/](conversion/README.md).
- **A small runner.** The usual library for this model needed about 10 seconds a picture and held 11.7 GB on the desktop PC. This app does the same steps itself, in about 130 lines (`recipe.py`), without that library.
- **A decoder that calculates in 8 bits**, and **all cores** of the processor instead of only the fast ones.
- **Nothing loaded twice.** In the fast setup the three parts stay in memory. Together: about 5 seconds a picture and 7.65 GB on the same PC.

The calculating itself is done by [OpenVINO](https://github.com/openvinotoolkit/openvino), Intel's open-source engine. This app is the part around it.

## The model and its licences

The code in this repo is ours and is under the MIT licence. **The model is not ours and is not under the MIT licence.** The model files are not in this repo. The app downloads them at the first start from our page on Hugging Face:

**https://huggingface.co/hassancs91/sana-sprint-0.6b-openvino-int8**

That page holds a *conversion* of other people's work: we changed the form of the files (OpenVINO form, 8-bit weights, the decoder rebuilt to calculate in 8 bits). The scripts that made them are in [conversion/](conversion/README.md). The model itself was made by:

| Part | Made by | Licence |
|---|---|---|
| Main model: [Sana-Sprint 0.6B](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers) | NVIDIA | Apache 2.0 |
| Prompt reader: [Gemma 2 2B IT](https://huggingface.co/google/gemma-2-2b-it) | Google | [Gemma Terms of Use](https://gemma.ai/resources/terms) |
| Decoder: [DC-AE f32c32 SANA 1.1](https://huggingface.co/mit-han-lab/dc-ae-f32c32-sana-1.1-diffusers) | MIT Han Lab | MIT (its code: Apache 2.0) |

- The prompt reader is a modified Gemma model. By downloading or using it you agree to the [Gemma Terms of Use](https://gemma.ai/resources/terms), including the use restrictions of its section 3.2 and the [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy).
- The licence texts and notices for each part are on the Hugging Face page and are downloaded with the model into `models/`. Read them before you use the model or its pictures for more than trying it out.
- This release is not made, approved or endorsed by NVIDIA, Google or MIT Han Lab. Their names are used only to say where the files come from.

The libraries the app uses, and their licences, are listed in [NOTICE.md](NOTICE.md).

## Settings

Double-clicking `setup-and-run.cmd` needs no settings. If you want them, give them on the command line (for example `setup-and-run.cmd --setup low-memory`) or as environment variables.

| Command line | Environment variable | What it does |
|---|---|---|
| `--setup fast` / `low-memory` / `auto` | `NOGPU_IMAGES_SETUP` | The setup to start with. Without it: your last choice on the page, else `auto` |
| `--threads 8` | `NOGPU_IMAGES_THREADS` | How many threads the engine may use. Without it, or 0: every core |
| `--model-dir <folder>` | `NOGPU_IMAGES_MODEL_DIR` | A folder that already holds the model's files. Nothing is downloaded then |
| `--pictures-dir <folder>` | `NOGPU_IMAGES_PICTURES_DIR` | Where the pictures are kept. Without it: `pictures` in this folder |
| `--port 8188` | `NOGPU_IMAGES_PORT` | The port of the page |
| `--no-browser` | | Do not open the browser |

The model folder must hold these files:

```
text_encoder/openvino_model.xml
text_encoder/openvino_model.bin
transformer/openvino_model.xml
transformer/openvino_model.bin
vae_decoder_8bit_sums/openvino_model.xml
vae_decoder_8bit_sums/openvino_model.bin
tokenizer/tokenizer.json
```

## What is in this folder

<details>
<summary>Show the files, and how to run the tests</summary>

```
setup-and-run.cmd      double-click: prepares the app the first time, then starts it
benchmark.cmd          double-click: the timing test
requirements.txt       every package, with its exact version
nogpu_images/          the app
  app.py               the small web server behind the page
  page.html            the page
  painter.py           the two setups
  recipe.py            how a picture is made: read the prompt, two steps, decode
  model_files.py       the model's files and their first download
  download.py          downloads the files, continues after a dropped connection, checks them
  settings.py          names, places and limits
  meter.py             the CPU and RAM charts
  benchmark.py         the timing test
tools/setup.ps1        what setup-and-run.cmd runs to prepare the app
tests/                 tests that run without the model, and one that needs it
docs/images/           the pictures of this page
conversion/            how the model's files were made; the app does not need it
```

To run the tests: `.venv\Scripts\python -m pip install -r requirements-dev.txt` (on Windows with the app's own setup: `.uv\uv pip install --python .venv\Scripts\python.exe -r requirements-dev.txt`), then `.venv\Scripts\python -m pytest`.

</details>

## Support

This project is free. If you find it useful, a paid subscription to [my Substack](https://hasanaboulhasan.substack.com/subscribe) helps fund the next experiments. A star on this repo and your own benchmark numbers help too.

## Licence

The code: [MIT](LICENSE), copyright 2026 Hasan Aboul Hasan. The model: see [The model and its licences](#the-model-and-its-licences). Other people's work used here: [NOTICE.md](NOTICE.md).

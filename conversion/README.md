# How the model's files were made

These are the scripts that made the model files of NoGPU Images, the ones on
[huggingface.co/hassancs91/sana-sprint-0.6b-openvino-int8](https://huggingface.co/hassancs91/sana-sprint-0.6b-openvino-int8).

**You do not need this folder to use the app.** The app downloads the finished files. This folder is here so that anyone can see, and repeat, what we did to the original model.

## What you need

- **The original model**: the official Sana-Sprint 0.6B download, [Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers), 7.7 GB. It holds the main model, the prompt reader (Gemma 2 2B IT) and the decoder (DC-AE). Read its terms first: they are in [the app's README](../README.md#the-model-and-its-licences).
- **Python 3.13** and the packages in [`requirements.txt`](requirements.txt) of this folder. They are heavy (PyTorch among them) and are **not** the app's packages. Install them in an environment of their own:

  ```
  python -m venv .venv-conversion
  .venv-conversion\Scripts\python -m pip install -r conversion\requirements.txt
  ```

  The main ones: optimum-intel 2.4.1, optimum 2.3.1, OpenVINO 2026.5.1, NNCF 3.5.0, diffusers 0.41.0, transformers 5.15.1, PyTorch 2.15.0, numpy 2.5.5, tokenizers 0.22.2.
- **About 13 GB of free space**: 7.7 GB for the original and 4.5 GB for the result.
- **RAM**: we made the files on a PC with 32 GB. See the notes under each step.

Run every command from the top folder of this repo, with the Python of that environment.

## The three steps

| Step | Script | What it does | On our PC |
|---|---|---|---|
| 1 | `convert.py` | Exports every part of the original to OpenVINO form (`.xml` and `.bin`) in one run of optimum-intel. The weights of the prompt reader and of the main model are stored in 8 bits (NNCF weight compression, `int8_asym`). The decoder keeps its full numbers. | 185 seconds. RAM was not measured |
| 2 | `decoder_examples.py` | Makes 32 example latents: it reads 32 fixed prompts and runs the two steps of the main model for each (seeds 1000 to 1031), with the app's own `recipe.py`. No picture is made. | about 80 seconds. The prompt reader needs about 4.4 GB of RAM |
| 3 | `decoder_8bit.py` | Rebuilds the decoder so that it calculates in 8 bits: NNCF studies the examples, cut in quarters (128 pieces of 16 x 16 cells), and writes the new decoder (`nncf.quantize`). | 414 and 428 seconds. See the note on RAM |

```
python -m conversion.convert --source <the official download> --target <new folder>
python -m conversion.decoder_examples --model <new folder> --out <new folder>\examples.npy
python -m conversion.decoder_8bit --model <new folder> --examples <new folder>\examples.npy
```

Each script has `--help`. None overwrites anything: a target that is already there is refused. A step that fails removes what it wrote, says one plain line, and keeps the detail in a file beside the target (`<target>.error.txt`).

**The note on RAM for step 3.** Our first try studied whole latents (32 x 32 cells) and stopped with "bad allocation": the study asked for more RAM than the 32 GB PC had. That is why the script cuts every latent in four quarters. With quarters it ran. We did not measure its RAM exactly; in our check the PC's free RAM went down from about 15 GB to about 3 GB while it ran. So have 16 GB free, or expect it to fail.

## From the result to the released files

Step 1 writes more than the release holds. We copied only what a picture needs:

```
text_encoder/openvino_model.xml, openvino_model.bin, config.json
transformer/openvino_model.xml, openvino_model.bin, config.json
vae_decoder_8bit_sums/openvino_model.xml, openvino_model.bin, config.json
tokenizer/tokenizer.json
```

Left out: the image encoder (`vae_encoder`), the ordinary decoder (`vae_decoder`), the scheduler file, `model_index.json`, `openvino_config.json` and the other tokenizer files.

One change was made by hand, with no script: in `transformer/config.json` and `vae_decoder_8bit_sums/config.json` the conversion tool writes the folder of your own PC as `_name_or_path`. In the release we replaced it with the names of the makers' pages. So these two small files will not match the released ones; the app does not read them.

## Will you get the same files?

Only if the versions match, and probably only on a similar processor. `SHA256SUMS.txt` on the Hugging Face page holds the SHA-256 of every released file. What we checked ourselves, all on the PC that made the files (Intel Core Ultra 9 285K, Windows 11), with the versions above:

| Files | Made again, byte for byte the same? |
|---|---|
| Step 3: `vae_decoder_8bit_sums/openvino_model.xml` and `.bin` | **Yes.** Made again on 2026-12-29 with the scripts of this folder, from the examples of step 2. Both files have the released SHA-256 |
| Step 2: the 32 example latents | **Yes.** Made again on 2026-12-29 with the script of this folder: the same bytes as the file of 2026-12-19 |
| Step 1: `transformer/openvino_model.bin` | **Yes, once**, but not with `convert.py`: a smaller script exported the main model alone through the same optimum-intel export, and the weights file was the same |
| Step 1: everything else (`text_encoder`, `tokenizer.json`, `transformer/openvino_model.xml`, the ordinary decoder) | **Not verified.** `convert.py` was run once, on 2026-12-19. The script here is that script with the folder names turned into arguments; it was not run again |
| Any file, on another PC or another processor | **Not verified.** Another processor can give slightly different latents in step 2, and then another decoder in step 3 |

The scripts here are the lab's scripts, cleaned: the folders became arguments, and step 2 uses the app's `recipe.py` instead of the lab's copy of it (the same arithmetic).

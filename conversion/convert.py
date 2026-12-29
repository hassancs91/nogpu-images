"""Step 1: the official Sana-Sprint 0.6B files in OpenVINO form, with 8-bit weights.

  python -m conversion.convert --source <the official download> --target <new folder>

The source is the folder of Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers (7.7 GB).
One run of optimum-intel exports every part. The weights of the prompt reader (text_encoder)
and of the main model (transformer) are stored in 8 bits; the decoder keeps its full numbers
here and is rebuilt in step 3. Exit code: 0 done, 1 failed, 2 refused.
"""

import argparse
import sys
import time
from pathlib import Path

from .common import MISSING, new_place, refuse, whole

EIGHT_BIT_PARTS = ("text_encoder", "transformer")


def arguments(given=None):
    parser = argparse.ArgumentParser(
        prog="python -m conversion.convert",
        description="Step 1: export Sana-Sprint 0.6B to OpenVINO form with 8-bit weights.",
    )
    parser.add_argument(
        "--source", type=Path, required=True, help="the folder of the official download"
    )
    parser.add_argument(
        "--target", type=Path, required=True, help="the folder to make; it must not be there yet"
    )
    return parser.parse_args(given)


def main(given=None):
    args = arguments(given)
    source = args.source.resolve()
    if not (source / "model_index.json").is_file():
        refuse(f"This is not the official download (no model_index.json in it): {source}")
    target = new_place(args.target, "The target folder")
    try:
        from optimum.intel import OVPipelineQuantizationConfig, OVWeightQuantizationConfig

        # optimum-intel 2.4.1 forgot this name in its own list, so it is taken from its module
        from optimum.intel.openvino.modeling_diffusion import OVSanaSprintPipeline
    except ImportError:
        refuse(MISSING)
    eight = OVWeightQuantizationConfig(bits=8)
    start = time.perf_counter()
    with whole(target) as part:
        pipe = OVSanaSprintPipeline.from_pretrained(
            source,
            export=True,
            compile=False,
            quantization_config=OVPipelineQuantizationConfig(
                {name: eight for name in EIGHT_BIT_PARTS}
            ),
        )
        pipe.save_pretrained(part)
    print(f"converted in {time.perf_counter() - start:.0f} s: {target}", flush=True)
    for file in sorted(target.rglob("*.bin")):
        print(f"{file.stat().st_size / 1e9:6.2f} GB  {file.relative_to(target)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

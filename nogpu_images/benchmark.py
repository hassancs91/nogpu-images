"""The timing test: how long does this PC need for a picture, in each of the two setups?

  python -m nogpu_images.benchmark [--setup fast|low-memory|both] [--pictures 5] [--prompts 10]
                                   [--threads N] [--model-dir <folder>] [--results <folder>]

Each setup runs in a process of its own, so its RAM is counted alone. It makes the tiger picture
(seed 2), then the same prompt again a few times, then new prompts, and writes what it measured
to the results folder (default: benchmark-results/). Nothing is sent anywhere.
Close other programs first: the test waits for a quiet PC and says so when it never got one.
Exit code: 0 done, 1 a setup failed, 2 refused or stopped.
"""

import argparse
import hashlib
import json
import logging
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil

from . import model_files, settings
from .settings import FAST, GB, LOW_MEMORY, ROOT, SETUPS

PROMPT = "A tiger drinking from a jungle river, reflection in the water, morning light, photograph"
SEED = 2
# that picture's pixels on the PC it was first made on (sha256 of its RGB bytes); another
# processor can give slightly different pixels, and that is not an error
REFERENCE_PIXELS = "d5da7505c777989bd9fb4b482c0d62013c0882d98950b9832a670ab6a8c16fd2"
NEW_PROMPTS = (
    "A red fox in a forest",  # the first is a warm-up and is given apart
    "A lighthouse on a cliff during a storm, huge waves, a warm beam of light, photograph",
    "Portrait of an old craftsman with a grey beard in his workshop, window light, photograph",
    "A hot air balloon over misty mountains at sunrise, layers of hills, photograph",
    "A bowl of ramen on a wooden table, steam rising, close-up photograph",
    "A sailing boat on a calm lake at dawn, fog, photograph",
    "A small robot watering plants on a balcony, soft light, illustration",
    "A snowy village street at night with warm windows, photograph",
    "A macaw taking off from a branch, wings open, dark green jungle, photograph",
    "An astronaut sitting in a field of sunflowers at sunset, golden light, photograph",
    "An old stone bridge over a mountain stream in autumn, photograph",
)
QUIET_PERCENT, QUIET_SECONDS, QUIET_TRIES = 5.0, 10, 18
MOST_SECONDS = 3600  # one setup; a PC that needs longer is not measured
LOG = logging.getLogger("nogpu_images")


def say(message):
    print(message, flush=True)
    LOG.info(message)


def write_whole(path, text):
    """The whole file or nothing: written beside its place, then moved onto it."""
    part = path.with_name(path.name + ".part")
    part.write_text(text, encoding="utf-8")
    part.replace(path)


def peak_ram_gb():
    """The most RAM this process has held so far, in GB of 10^9 bytes."""
    memory = psutil.Process().memory_info()
    if hasattr(memory, "peak_wset"):  # Windows: the peak working set
        return round(memory.peak_wset / GB, 2)
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak * (1 if sys.platform == "darwin" else 1024) / GB, 2)


def fingerprint(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


# ---------------------------------------------------------------- one setup, in its own process


def worker(setup, pictures, prompts, threads, model, into, result):
    """Run one setup and write what it measured. Started by main() as a process of its own."""
    born = psutil.Process().create_time()
    from . import recipe
    from .painter import painter_for

    used, real = [], recipe.CORE.compile_model

    def compile_model(*args, **named):  # remember the threads the engine really gives each part
        made = real(*args, **named)
        used.append(int(made.get_property("INFERENCE_NUM_THREADS")))
        return made

    recipe.CORE.compile_model = compile_model

    def timed(prompt, seed, name):
        """One picture, from the prompt handed in to the PNG on the drive."""
        start = time.perf_counter()
        image, seconds, parts = painter.paint(prompt, seed)
        image.save(into / name)
        whole = time.perf_counter() - start
        say(f"  {name}: {whole:.2f} s")
        return {
            "seconds": round(whole, 3),
            "picture_seconds": round(seconds, 3),
            "parts": parts,
            "file": name,
            "pixels": fingerprint(image),
        }

    start = time.perf_counter()
    painter = painter_for(setup, model, threads)
    loading = time.perf_counter() - start
    first = timed(PROMPT, SEED, f"{setup}-first.png")
    facts = {
        "threads_asked": settings.engine_threads(threads)["INFERENCE_NUM_THREADS"],
        "loading_seconds": round(loading, 2),
        "first_picture_from_start_seconds": round(time.time() - born, 2),
        "first_picture": first,
        "same_prompt": [timed(PROMPT, SEED, f"{setup}-same-{n}.png") for n in range(pictures)],
        "peak_ram_gb_same_prompt": peak_ram_gb(),
    }
    asked = NEW_PROMPTS[: prompts + 1] if prompts else ()  # the first one is the warm-up
    new = [timed(p, SEED + n, f"{setup}-new-{n}.png") for n, p in enumerate(asked)]
    facts |= {
        "new_prompt_warm_up": new[0] if new else None,
        "new_prompt": new[1:],
        "peak_ram_gb": peak_ram_gb(),
        "threads_used": used,
    }
    write_whole(result, json.dumps(facts, indent=1))


# ---------------------------------------------------------------- the whole test


def cpu_name():
    if sys.platform == "win32":
        try:
            import winreg

            key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as opened:
                return str(winreg.QueryValueEx(opened, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith(("model name", "model\t")):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def machine():
    """The facts of this PC that a timing needs. No user name, no PC name, no serial number."""
    import numpy
    import openvino

    memory = psutil.virtual_memory()
    return {
        "cpu": cpu_name(),
        "physical_cores": psutil.cpu_count(logical=False) or "unknown",
        "logical_cores": psutil.cpu_count() or "unknown",
        "ram_gb": round(memory.total / GB, 1),
        "ram_free_gb": round(memory.available / GB, 1),
        "system": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python": sys.version.split()[0],
        "openvino": openvino.__version__,
        "numpy": numpy.__version__,
    }


def wait_for_quiet():
    """Wait until other programs leave the CPU alone; returns the last reading and whether it
    was quiet. A busy PC gives slower numbers."""
    load = 100.0
    for _ in range(QUIET_TRIES):
        load = psutil.cpu_percent(QUIET_SECONDS)
        if load < QUIET_PERCENT:
            return load, True
        say(f"  the CPU is {load:.0f}% busy with other programs: waiting for a quiet PC...")
        time.sleep(5)
    return load, False


def one_setup(setup, args, model, into):
    """Start the setup's process, return what it measured or why it did not run."""
    say(f'\nSetup "{setup}": {SETUPS[setup]}')
    load, quiet = wait_for_quiet()
    result = into / f"{setup}.json"
    command = [sys.executable, "-m", "nogpu_images.benchmark", "--worker", setup]
    command += ["--pictures", str(args.pictures), "--prompts", str(args.prompts)]
    command += ["--threads", str(args.threads), "--model-dir", str(model)]
    command += ["--into", str(into), "--result", str(result)]
    try:
        code = subprocess.run(command, timeout=MOST_SECONDS, check=False, cwd=ROOT).returncode
    except subprocess.TimeoutExpired:
        say(f'Setup "{setup}" stopped: it took more than {MOST_SECONDS // 60} minutes.')
        return {"failed": "took too long"}
    except OSError:
        LOG.exception("setup %s could not start", setup)
        code = 1
    if code or not result.is_file():
        say(f'Setup "{setup}" failed. Details: benchmark-log.txt in the results folder.')
        return {"failed": "see benchmark-log.txt"}
    facts = json.loads(result.read_text(encoding="utf-8"))
    result.unlink()
    facts["cpu_busy_before_percent"], facts["pc_was_quiet"] = load, quiet
    for name in ("same_prompt", "new_prompt"):
        times = [p["seconds"] for p in facts[name]]
        if times:
            facts[f"{name}_median_seconds"] = round(statistics.median(times), 2)
            facts[f"{name}_range_seconds"] = [min(times), max(times)]
    marks = {p["pixels"] for p in [facts["first_picture"], *facts["same_prompt"]]}
    facts["same_prompt_pictures_all_the_same"] = len(marks) == 1
    facts["same_pixels_as_the_reference"] = marks == {REFERENCE_PIXELS}
    return facts


def readable(report):
    """The short page a person reads."""
    pc = report["machine"]
    lines = [
        "NoGPU Images: timing test",
        f"Made {report['made']}",
        "",
        f"CPU      {pc['cpu']} ({pc['physical_cores']} cores, {pc['logical_cores']} logical)",
        f"RAM      {pc['ram_gb']} GB, {pc['ram_free_gb']} GB free at the start",
        f"System   {pc['system']}",
        f"Engine   OpenVINO {pc['openvino']}, Python {pc['python']}",
        "One 1024 px picture, 2 steps, CPU only. Times: from the prompt to the PNG on the drive.",
    ]
    for name, facts in report["setups"].items():
        lines += ["", f'Setup "{name}": {SETUPS[name]}']
        if "failed" in facts:
            lines.append(f"  Not measured: {facts['failed']}")
            continue

        def row(key, facts=facts):
            if f"{key}_median_seconds" not in facts:
                return "not measured"
            low, high = facts[f"{key}_range_seconds"]
            return f"{facts[f'{key}_median_seconds']:.2f} s (from {low:.2f} to {high:.2f})"

        lines += [
            f"  A new prompt, median of {len(facts['new_prompt'])}".ljust(46) + row("new_prompt"),
            f"  The same prompt again, median of {len(facts['same_prompt'])}".ljust(46)
            + row("same_prompt"),
            "  From the start of the program to the first picture".ljust(46)
            + f"     {facts['first_picture_from_start_seconds']:.1f} s",
            "  Most RAM the program held".ljust(46) + f"{facts['peak_ram_gb']} GB",
            "  Threads the engine used".ljust(46) + f"{sorted(set(facts['threads_used']))}",
            "  Same pixels as the reference picture".ljust(46)
            + ("yes" if facts["same_pixels_as_the_reference"] else "no (normal on another CPU)"),
        ]
        if not facts["pc_was_quiet"]:
            lines.append(
                f"  Note: other programs kept the CPU {facts['cpu_busy_before_percent']:.0f}% "
                "busy, so these times are slower than they could be."
            )
    return "\n".join(lines) + "\n"


def run(args):
    chosen = settings.read({"model_dir": args.model_dir, "threads": args.threads})
    results = settings.folder(args.results, "The results folder")
    try:
        results.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            filename=results / "benchmark-log.txt",
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(message)s",
            encoding="utf-8",
        )
    except OSError:
        raise settings.SettingProblem(f"The results folder cannot be written: {results}") from None
    model = model_files.ensure(chosen.model_dir, chosen.own_model_dir)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    into = results / f"pictures-{stamp}"
    into.mkdir()
    pc = machine()
    say(f"{pc['cpu']}, {pc['logical_cores']} logical cores, {pc['ram_free_gb']} GB of RAM free.")
    say("Do not use the PC until it says Done.")
    names = list(SETUPS) if args.setup == "both" else [args.setup]
    report = {
        "what": "NoGPU Images timing test",
        "made": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "prompt": PROMPT,
        "seed": SEED,
        "ram_unit": "GB = 10^9 bytes; the most RAM is the process's peak",
        "machine": pc,
        "setups": {name: one_setup(name, args, model, into) for name in names},
    }
    write_whole(results / f"results-{stamp}.json", json.dumps(report, indent=1))
    page = readable(report)
    write_whole(results / "results.txt", page)
    say("\n" + page)
    say(f"Done. The numbers are in {results / 'results.txt'}")
    return 1 if any("failed" in facts for facts in report["setups"].values()) else 0


def from_command_line(arguments=None):
    parser = argparse.ArgumentParser(
        prog="python -m nogpu_images.benchmark", description="The timing test of NoGPU Images."
    )
    parser.add_argument("--setup", choices=["both", FAST, LOW_MEMORY], default="both")
    parser.add_argument("--pictures", type=int, default=5, help="repeats of the same prompt")
    parser.add_argument("--prompts", type=int, default=10, help="new prompts after a warm-up")
    parser.add_argument("--threads", default="0", help="threads for the engine; 0: every core")
    parser.add_argument("--model-dir", help="a folder that already holds the model's files")
    parser.add_argument("--results", default=str(ROOT / "benchmark-results"))
    parser.add_argument("--worker", choices=[FAST, LOW_MEMORY], help=argparse.SUPPRESS)
    parser.add_argument("--into", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(arguments)
    if not 1 <= args.pictures <= 20:
        parser.error("--pictures is 1 to 20")
    if not 0 <= args.prompts <= len(NEW_PROMPTS) - 1:
        parser.error(f"--prompts is 0 to {len(NEW_PROMPTS) - 1}")
    if args.worker and not (args.into and args.result and args.model_dir):
        parser.error("--worker is started by the test itself")
    return args


def main(arguments=None):
    args = from_command_line(arguments)
    try:
        if args.worker:
            logging.basicConfig(
                filename=args.into.parent / "benchmark-log.txt",
                level=logging.INFO,
                format="%(asctime)s %(levelname)s %(message)s",
                encoding="utf-8",
            )
            threads = settings.whole_number(args.threads, "threads", 0, settings.cores())
            worker(
                args.worker,
                args.pictures,
                args.prompts,
                threads,
                args.model_dir,
                args.into,
                args.result,
            )
            return 0
        return run(args)
    except (settings.SettingProblem, model_files.ModelProblem) as wrong:
        print(f"Stopped: {wrong}", flush=True)
        return 2
    except KeyboardInterrupt:
        print("Stopped by you.", flush=True)
        return 2
    except Exception:
        LOG.exception("the test failed")
        print("The test failed. Details: benchmark-log.txt in the results folder.", flush=True)
        return 1 if args.worker else 2


if __name__ == "__main__":
    sys.exit(main())

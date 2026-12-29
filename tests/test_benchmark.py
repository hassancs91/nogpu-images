"""The timing test's own parts that need no model: its arguments and its report."""

import pytest

from nogpu_images import benchmark


def test_the_arguments_a_person_gives_are_the_ones_the_setup_process_accepts():
    args = benchmark.from_command_line(["--setup", "fast"])
    assert (args.pictures, args.prompts) == (5, 10)
    worker = ["--worker", "fast", "--pictures", str(args.pictures), "--prompts", str(args.prompts)]
    worker += ["--model-dir", "m", "--into", "i", "--result", "r"]
    assert benchmark.from_command_line(worker).prompts == 10


@pytest.mark.parametrize("bad", [["--pictures", "0"], ["--prompts", "11"], ["--setup", "turbo"]])
def test_bad_arguments_are_refused(bad):
    with pytest.raises(SystemExit):
        benchmark.from_command_line(bad)


def test_the_report_reads_plainly_also_for_a_setup_that_failed():
    picture = {"seconds": 5.0}
    measured = {
        "new_prompt": [picture, picture],
        "same_prompt": [picture],
        "new_prompt_median_seconds": 5.0,
        "new_prompt_range_seconds": [4.9, 5.1],
        "same_prompt_median_seconds": 4.4,
        "same_prompt_range_seconds": [4.4, 4.4],
        "first_picture_from_start_seconds": 10.4,
        "peak_ram_gb": 7.65,
        "threads_used": [24, 24, 24],
        "same_pixels_as_the_reference": False,
        "pc_was_quiet": False,
        "cpu_busy_before_percent": 40.0,
    }
    pc = {"cpu": "A CPU", "physical_cores": 8, "logical_cores": 16, "ram_gb": 16.0}
    pc |= {"ram_free_gb": 9.0, "system": "Windows 11", "openvino": "2026.5.1", "python": "3.13"}
    report = {"made": "today", "machine": pc}
    report["setups"] = {"fast": measured, "low-memory": {"failed": "took too long"}}
    page = benchmark.readable(report)
    assert "5.00 s (from 4.90 to 5.10)" in page and "7.65 GB" in page and "[24]" in page
    assert "normal on another CPU" in page and "40% busy" in page
    assert "Not measured: took too long" in page

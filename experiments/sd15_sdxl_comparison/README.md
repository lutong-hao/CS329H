# Matched SD1.5 / SDXL comparison

`compare.py` and `protocol.json` preserve the December 5 matched 512px, ten-step
generation/scoring experiment. The protocol fixes prompts, seeds, sampling
settings, and model identities. Install the experiment's `requirements.txt` in a
CUDA environment; inspect `python compare.py --help` for the output-directory
argument. Copy `protocol.json` into that output directory before running.

This is separate from the measured 512px LoRA experiment. Source availability
does not imply that a pending generation job has completed; generated outputs
and completion status belong to the original run's output directory.

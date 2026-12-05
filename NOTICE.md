# Notice

This repository contains:

- `patches/0001-qwen4-q4lite-on-strata-0.2.14.patch` and `patches/0002-expert-downs-iq2-iq3-q4k.patch`: changes to
  files of **Strata** (https://github.com/Niko1221/Strata), Copyright (c) 2026 Niko1221 and the Strata contributors,
  licensed under the MIT License (see `LICENSE`). Apply them, in order, to the `v0.2.14` tag.
- `scripts/`, `bench/`, `configs/`, `profile/`, `README.md`, `BENCHMARKS.md`: written (or, for `profile/`, generated) for this port and released under the same MIT License.

Not included and not redistributed: Strata's own source, the Qwen4-35B-A3B weights (Qwen, Apache 2.0) and Unsloth's GGUF
files. Download them from their original sources.

This is an unofficial port. The Strata authors don't maintain it or answer for it.

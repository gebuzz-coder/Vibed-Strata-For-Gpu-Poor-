# Qwen4-35B-A3B on Strata 0.2.14, for 8 GB GPUs

An unofficial port of **Qwen4-35B-A3B** (Unsloth GGUF) to **Strata 0.2.14**'s engine, built for small cards: an
**8 GB VRAM / 32 GB RAM** laptop. The official Strata (0.2.26+) and PolyStrata (poly.10+) releases support Qwen4 now;
this fork exists because the older 0.2.14 engine leaves more VRAM for experts, which matters a lot on 8 GB.

Measured on an RTX 4070 Laptop (8 GB), Ryzen 9 7940HS, 32 GB RAM, Windows 11, Unsloth **UD-Q3_K_XL**, 128K context,
~110K-token prompt (t/s):

| Engine | Short-chat decode | Prefill | Decode after the prompt |
|---|---|---|---|
| llama.cpp, tuned for prefill (`--n-cpu-moe 40 -ub 2048`; MTP, no gain) | 24-25 | ~705 | 22-23 |
| PolyStrata poly.10 (8 GB tuning + BasinKV) | 50 | 784 | 51 |
| Strata 0.2.26 + MTP + tail skip 6, `--prefill 6400` | 42 | 2,063 | 39 |
| **This fork + MTP + tail skip 6, `--prefill 7168`** | **60** | **2,050** | **64** |

The two Strata rows: medians of 4 runs each, the engines alternated in one session with a warm cache (A/B/A/B), each
pinned to the full chunk its own planner uses when RAM allows (6,400 / 7,168). PolyStrata's Qwen4 runtime has no such
RAM-based chunk planner and was not pinned.
**Prefill is a tie; this fork decodes ~1.6x faster** (exact routing on both: ~1.7x). At 256K, pinned A/B/A/B, it leads 0.2.26 on both
(1,761-1,803 vs 1,120-1,136 prefill, 60 vs 35-38 decode), and at 512K too (1,316 vs 992, 47 vs 24); 900K was tested on this fork only. Where the official engines are better: PolyStrata with
8+ parallel chats (short chats and 20K prompts), Strata 0.2.26 on 70K prefill.

`--prefill auto` (the default on both engines) picks the prompt chunk size at startup from the free RAM; on this
laptop the smaller chunks it sometimes picks cost up to ~40% of prefill. Pin the full size the engine uses for that
context (its log prints "prefill plan: chunk N"): 7,680 at 64-70K, 7,168 at 128K, 5,888 at 256K on this fork. The
shipped 128K config pins 7168; a too-large pin also hurts (7,168 at 256K: -15%).

Built and tested on 8 GB. The decode gain is not the expert cache: both engines hold about the same number of
experts (1,677 vs 1,711 slots) with the same hit rate (72-79%), and 0.2.26's newer cache-swap policy made no
difference when turned off. Both accept the same MTP drafts; a verify round takes ~40 ms here vs ~60 ms on 0.2.26.
So it sits in the per-token compute path, and how it carries over to 12-24 GB cards is unknown. Reports welcome.

**Smaller quants** (patch 0002), same 128K setup, 2 runs each after a cold first prompt:

| Quant (shard 1) | Expert file | Short-chat decode | ~110K code prompt: prefill / decode after | Probe / needles at 95K |
|---|---|---|---|---|
| UD-Q3_K_XL (19 GB) | 15 GiB | 62 | 2,037-2,052 / 61-63 | 6/6, 5/5 |
| UD-IQ2_XS (13 GB) | 9.5 GiB | 70-78 | 2,015-2,045 / 67-74 | 6/6, 5/5 |
| UD-IQ1_M (11 GB) | 7.9 GiB | 85-89 | 2,174-2,184 / 73-80 | 6/6, 5/5 |

Same quants on the official engines: Strata 0.2.26 refuses both at startup (no GPU kernels for IQ2 expert downs).
PolyStrata runs them: UD-IQ2_XS ~820 prefill / 70-81 decode, UD-IQ1_M ~790 / 77-86 (6/6, 5/5 each), so at 1-2 bits
PolyStrata decodes about as fast as this fork, and this fork keeps ~2.5x the prefill.

The smaller expert files leave more of the experts in VRAM and RAM, so decode goes up; prefill barely changes. The
probe and the needle test don't show the quality lost at 1-2 bits (they are easy); expect it on harder work.

Quality: 6/6 on a graded probe (math, logic, code, tool call) and 5/5 hidden codes recalled from a ~95K-token prompt on
every engine (this fork also at 211K). Greedy output starts to differ from llama.cpp within the first few tokens
(the engine isn't deterministic run to run either); it stays fluent and correct. Strata 0.2.26 ran with its own pack
and engine plus two things of mine: an offline patch (removes network calls, no engine code) and this fork's Q2_0
MTP draft (the stock Q8_0 draft needs ~2 GB of VRAM); KV, context and VRAM settings as above. Full tables (70K-900K, concurrency, settings, quants): [BENCHMARKS.md](BENCHMARKS.md).
One machine: your results will differ.

## What the fork changes

Two patches on top of Strata **v0.2.14** ([patches/](patches/)), plus scripts ([scripts/](scripts/)):

- **Engine:** built with `-DSTRATA_GEOMETRY=q4_lite` (Qwen4's shape is already in 0.2.14's source). `block_count` 41
  counts llama.cpp's in-file MTP block, so the loader subtracts `nextn_predict_layers`, and the native-dense loader
  skips the MTP block's tensors.
- **Tokenizer:** `qwen4` = Qwen3.5's split rule + `ignore_merges` (as in llama.cpp).
- **Pack tool (`iq_pack.py`):** splits llama.cpp's merged tensors (`hc_*_down_inject`, `ssm_beta_alpha`) and serves
  `attn_qkv` / `attn_gate` from a side GGUF; leaves the MTP block out; `--down-q5k` rewrites the Q4_K expert downs as
  Q5_K in `experts.bin` (bit-exact: same scales and nibbles + a zero 5th bit; 0.2.14 has no Q4_K down kernel).
- **MTP:** `mtp_rt.py` reads Qwen4's sizes from the tensors; `qwen4_mtp_src.py` rebuilds the draft layer from
  Unsloth's `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` with Q2_0 experts: ~300 MB of VRAM, 69-83% of drafts accepted.
- **Patch 0002, smaller quants:** adds IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / Q4_K to the engine's list of expert
  down-projection types. 0.2.14's grouped expert kernels are templates that already handle these types for gate/up;
  only the list was missing them (Strata 0.2.26 lists the IQ3 / Q4_K ones the same way). Q3_K_XL runs unchanged with
  it (same prefill, decode and scores).

## Setup (Windows, NVIDIA)

You need git, Python 3.12 with a venv, Visual Studio 2022 Build Tools (C++), the CUDA Toolkit, CMake and Ninja, about
**70 GB** of disk (model 31 GB, expert file 17 GB, side files) and 32 GB RAM.

**1. Get this repo and Strata 0.2.14, apply the patches**
```bat
git clone https://github.com/gebuzz-coder/Vibed-Strata-For-Gpu-Poor-
git clone https://github.com/Niko1221/Strata Strata-0.2.14-qwen4
cd Strata-0.2.14-qwen4
git checkout v0.2.14
git apply ..\Vibed-Strata-For-Gpu-Poor-\patches\0001-qwen4-q4lite-on-strata-0.2.14.patch
git apply ..\Vibed-Strata-For-Gpu-Poor-\patches\0002-expert-downs-iq2-iq3-q4k.patch
python -m venv venv && venv\Scripts\pip install -r requirements.txt
venv\Scripts\pip install gguf numpy
```

**2. Build the engine:** edit the three lines at the top of `scripts\build-windows.bat`, run it. The last line must
print `q4_lite`.

**3. Download the model** from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF):
both shards of one quant (UD-Q3_K_XL, UD-IQ2_XS and UD-IQ1_M are tested; shard 2, the 11.5 GB n-gram table, is the
same file in every quant, so a second quant only needs its shard 1 next to a copy or hard link of shard 2), and
`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` for MTP.

**4. Pack** (from the Strata folder, with the venv's python):
```bat
python tools\iq_pack.py --gguf <models>\Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf --out <pack> --compat-bf16 --down-q5k
python path\to\scripts\qwen4_side_gguf.py <models>\Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf <pack>\qwen4-side-qkvgate.gguf
python path\to\scripts\finish_pack.py <pack>
```
(For the IQ quants, `--experts-bin` in place of `--down-q5k`; `--down-q5k` is harmless either way.)
`finish_pack.py` trims the MTP layer off `experts.bin`, removes the `{% generation %}` tags 0.2.14's server can't parse
from the chat template, and writes a neutral `expert-profile-40x256.bin`. The config points at the shipped
`profile\expert-profile-40x256-qwen4.bin` instead, a profile built from Qwen4's real routing (Strata's 45-prompt set
plus 4 summaries, with Strata's `collect_profile_traces.py` / `make_profile_mix.py`; `scripts\make_profile_qwen4.py`).
With the chunk size pinned it measured the same as the neutral one (within 1%), so either works.

**5. MTP draft layer** (optional, recommended: about +40% decode):
```bat
python path\to\scripts\qwen4_mtp_src.py <models>\mtp-Qwen4-35B-A3B-Q8_0.gguf <mtp>\src
python tools\mtp_pack.py --src <mtp>\src --experts q2_0 --out <mtp>\mtp-q2_0.gguf
python tools\mtp_rt.py --gguf <mtp>\mtp-q2_0.gguf --out <mtp>\rt
copy data\draft_vocab.bin <mtp>\rt\
```

**6. Run:** fill in the paths in `configs\qwen4-128k-mtp.json` and `configs\start-qwen4-128k.bat`, start the .bat.
It serves an OpenAI-compatible API at `http://127.0.0.1:8080/v1` (model `qwen4-35b-a3b-ud-q3_k_xl`).

**7. Pictures** (optional): the server runs the image encoder as a separate program, so a newer one works with this
engine. 0.2.14's own encoder doesn't know Qwen4's projector, but `strata-vision.exe` from a recent PolyStrata release
does (tested with [v0.2.20-poly.10](https://github.com/simplexai-labs/PolyStrata/releases/tag/v0.2.20-poly.10)'s Windows
zip; thanks to the Reddit user who found this). Put it in `build-vision\bin\` of the fork's tree, then add `"--vision"`
to the config's `args` and this section to the config:
```json
"vision": {
  "exe": "C:\\path\\to\\Strata-0.2.14-qwen4\\build-vision\\bin\\strata-vision.exe",
  "mmproj": "C:\\path\\to\\models\\mmproj-F16.gguf",
  "model": "C:\\path\\to\\models\\Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf",
  "gpu": false,
  "threads": 8
}
```
`mmproj-F16.gguf` is in Unsloth's Qwen4-35B-A3B GGUF repo. `"gpu": false` runs the encoder on the CPU, so it takes no
VRAM; one test image (text plus shapes) was read correctly in 12 s.

## Reproducing the benchmarks

[bench/](bench/) holds the test as a client for any OpenAI-compatible server, so the same script measures this fork,
Strata, PolyStrata and llama-server. Start a server, then for example:

```bat
python bench\qwen4_bench.py --label fork-128k --code-dir <Strata source tree> --docs-dir <llama.cpp>\docs --warm --probe --niah 320000
python bench\qwen4_bench.py --label fork-conc --code-dir <Strata source tree> --concurrency 1,2,4
python bench\parity_api.py --a http://127.0.0.1:8092 --b http://127.0.0.1:8080
```

`qwen4_bench.py` does the short chat, the ~110K-token code and docs prompts, the 6-prompt probe, the 5-needle test and
concurrency; `parity_api.py` puts two servers' greedy answers side by side. For engine A/B tests, pin `--prefill` on
the Strata engines and alternate them in one session with `--warm` (see BENCHMARKS.md).

## Settings that mattered on 8 GB

- `--prefill N`: pins the prompt chunk size. At 128K, `auto` chose 3,328-7,168 depending on free RAM at startup, and
  prefill followed it (~1,500 at 3,328, ~2,050 at 7,168). Use the context's full size: 7,680 (64-70K), 7,168 (128K),
  5,888 (256K). Left on `auto` for 512K+, where RAM is tight.
- `--kv-resident 20480`: KV beyond 20K cells per attention layer lives in pinned RAM. It makes 256K usable (without
  it, 256K left 34 MiB of VRAM and prefill fell to 549 t/s).
- `--vram-reserve-mib 128`: more expert slots on the GPU, better decode.
- `STRATA_ROUTE_TAIL_SKIP=6` (config `env`): skips low-ranked experts that are not in VRAM. Lossy, but the probe
  (6/6) and the 5-needle recall test (5/5 at 95K and 211K) are unchanged. About +10-15% decode over exact routing
  (`0`); its prefill gain was measured with `--prefill auto`, so part of it may be the chunk-size effect.
- The first long prompt after a reboot or after running another engine is slow (~800 t/s) while Windows loads the
  expert file into its cache; later prompts run at full speed.
- `--spec 3`: draft lengths 2-5 all measured within noise.
- Context: 70K-128K for chat, 256K/512K for long documents. **900K** works with `"--kv", "q4_0"` and other apps
  closed (871K-token prompt: 811 t/s, 18 min to the first token). **1M does not fit 32 GB RAM.**
- Several chats at once: `"parallel": 4` at 70K is the sweet spot (48 t/s combined); 8 slots or 256K + slots run out
  of VRAM on 8 GB.

## Limits

- Tested on one Windows laptop with an RTX 4070 (sm_89). Linux, AMD and other cards: untested.
- Pictures need PolyStrata's newer image encoder (setup step 7); 0.2.14's own doesn't know Qwen4's projector.
- Quants: with patch 0002 every Unsloth quant except UD-IQ1_S should load (its IQ1_S gate/up has no 0.2.14 kernel);
  UD-Q3_K_XL, UD-IQ2_XS and UD-IQ1_M are tested. Without patch 0002, UD-Q3_K_XL is the smallest that loads. See
  [BENCHMARKS.md](BENCHMARKS.md#which-unsloth-quants-load).
- 8+ parallel chats: PolyStrata does much better (79 vs 14 t/s combined at 8 slots).
- Unofficial and not maintained by the Strata authors. Please don't report its problems upstream.

## Credits and license

All the real engine work (the `q4_lite` shape, QSA/PLE/hyper-connection kernels, MTP, KV streaming, the pack tools) is
[Strata](https://github.com/Niko1221/Strata)'s, by Niko1221 and the Strata contributors, under the MIT license
([LICENSE](LICENSE)). This fork's patch and scripts are released under the same MIT terms; see [NOTICE.md](NOTICE.md).
The model is Qwen's (Apache 2.0); the GGUF files are Unsloth's.

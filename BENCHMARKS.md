# Benchmarks

**Machine:** RTX 4070 Laptop (8 GB VRAM), Ryzen 9 7940HS, 32 GB RAM, Windows 11. **Power:** G-Helper Turbo, plugged in,
for every run. **Model:** Qwen4-35B-A3B Unsloth UD-Q3_K_XL for every engine. **Versions:** this fork (Strata 0.2.14
engine + patch), Strata v0.2.26 (official), PolyStrata v0.2.20-poly.10, llama.cpp master of the same day. All built from
source for sm_89.

**Method:** the same Python harness for every engine, through each one's OpenAI-compatible server. Prefill = prompt
tokens / time to the first streamed token; decode = generated tokens / generation time (256 tokens, greedy). Long
prompts are either source files ("code") or llama.cpp's Markdown documentation ("docs", mostly English prose), a
different slice each run so nothing is cached between runs. 128K numbers are medians of 2-4 runs; other sizes are single
runs with `--prefill auto`.

**Quality checks:**
- A 6-prompt graded probe (arithmetic, letter count, primes, ordering logic, a Python function run against tests, a
  tool call) with thinking on: **6/6 on every engine and setting**, tail skip on or off.
- Needle in a haystack: five codes hidden at 5/25/50/75/95% depth of a Markdown prompt, one greedy request, scored
  on the codes recalled with the right label. **5/5 on every engine at ~95K tokens** (this fork with tail skip 6 and
  0, Strata 0.2.26 with tail skip 0 and 6, PolyStrata BasinKV, llama.cpp), and **5/5 for this fork at 211K tokens**
  (256K context).
- Greedy parity against llama.cpp (5 prompts, 64 tokens): tokenizer 35/35 test strings identical. The 0.2.14 engine
  isn't deterministic run to run (two runs of the same build, same prompt, agree for 2-37 tokens), so these are not
  exact-match tests; they show the output stays sane. With exact settings
  (no MTP, tail skip 0) the output is identical for 8/8, 49, 12 and 8 tokens, then drifts into different but fluent,
  correct text, as is normal between engines. With the shipped settings (MTP + tail skip 6) it drifts sooner (4-9
  tokens), still fluent and correct. On one prompt every Strata engine picks a different first word than llama.cpp
  (a near-tie).

## 128K context, one request at a time

### The head-to-head: fixed chunk size, alternated in one session (A/B/A/B)

Both engines with MTP (the same Q2_0 draft), tail skip 6, int8 KV, kv-resident 20480, reserve 128, neutral profile,
and the prompt chunk size pinned (`--prefill`). Each server start: one warm-up long prompt, then 2 measured runs on
~106-112K-token code prompts. Order: 0.2.26, fork, 0.2.26, fork. Each engine is pinned to the full chunk size its own
planner uses when RAM allows (6,400 on 0.2.26, 7,168 on this fork), so neither runs a size it would not pick itself.

| Engine | Runs | Prefill (median, range) | Decode after the prompt | Short-chat decode |
|---|---|---|---|---|
| Strata 0.2.26, `--prefill 6400` | 4 | **2,063** (2,057-2,092, plus one 949 outlier) | 39 (38-39) | 42 |
| This fork, `--prefill 7168` | 4 | **2,050** (2,026-2,054) | **64** (54-66) | **60** |

**Prefill ties; this fork decodes ~1.6x faster.** With exact routing on both (tail skip 0, `--prefill auto`, one
A/B/A/B): this fork 1,610-1,669 prefill / 52-58 decode, 0.2.26 1,198-1,406 / 30-33.

**Why earlier numbers disagreed:** with `--prefill auto` (the default), each engine picks its chunk size at startup
from the free RAM, trading chunk size for fewer reads from the drive. On this laptop the smaller chunks are slower:

| Chunk chosen at startup | This fork, ~110K prefill | Strata 0.2.26, ~110K prefill |
|---|---|---|
| 3,328 | ~1,450-1,520 | ~1,200-1,250 |
| 4,096 | ~1,700-1,850 | ~1,370-1,410 |
| 4,864-5,632 | ~1,750-1,940 | - |
| full size kept (7,168 / 6,400) | ~2,040 | ~2,080-2,170 |

So every earlier single number for either engine (0.2.26: 1,234, 1,391, 1,689, 1,975) depended on which chunk the
planner chose that session.

**256K, pinned, A/B/A/B** (2 runs per server, ~245K-token prompts): 0.2.26 `--prefill 6400` 1,120 / 1,136 / 1,129 / 1,130
prefill, 35-38 decode; this fork `--prefill 7168` 1,510-1,594 / 57-62, and `--prefill 5888` (the full chunk this fork
uses at 256K) 1,761 / 1,803 / 60. The full chunk shrinks with context (this fork: 7,680 at 64-70K, 7,168 at 128K,
5,888 at 256K); pinning above it costs prefill. Unlike at 128K, 0.2.26 stays behind at 256K even at its best chunk.

**Where the decode gap comes from** (same runs, engine logs): not the expert cache. This fork: 1,677 cache slots
(2.67 GiB, Q5_K downs), decode hit rate 72-76%; 0.2.26: 1,711 slots (2.51 GiB, native Q4_K downs), 75-79%. 0.2.26's
newer "mid-coverage" swap policy (swaps 96 -> 192, decay 0.70 -> 0.92) was tested off (`STRATA_ADAPT_MID=0`, A/B/A):
decode 38-43 either way. Both engines accept the same drafts on the ~110K prompt (144 accepted, ~112 verify rounds per
256 tokens); a round takes ~40 ms here and ~60 ms on 0.2.26. So the gap is in the per-token compute path; which kernel,
the logs don't say.

### Other engines, and the earlier medians (default `--prefill auto`; prefill superseded by the table above)

| Engine (settings) | Short-chat decode | ~110K code prompt: prefill / decode after | ~105K docs prompt: prefill / decode after |
|---|---|---|---|
| llama.cpp, tuned for prefill (`--n-cpu-moe 40 -ub 2048 -b 2048`, q8_0 KV; MTP on, no gain on this build) | 24-25 | 692-718 / 22-23 (2 runs) | - |
| PolyStrata poly.10 (`--vram-pool --tail-skip 4 --defer-rank 4 --basinkv`) | 50 | 784 / 51 | 766 / 54 (1 run) |
| Strata 0.2.26 + MTP (tail skip off = its default) | 35 | 1,234 / 33 | 1,454 / 34-35 (warm run) |
| Strata 0.2.26 + MTP + tail skip 6 | 40 | 1,365 / 37 | - |
| This fork + MTP, tail skip 0 | 61 | 1,666 / 58 | 1,621 / 58-59 |
| This fork + MTP + tail skip 6 | 64 | 2,045 / 67 | 1,626-1,731 / 67-69 |

Medians of 3. llama.cpp at 128K needs all experts on the CPU (`--n-cpu-moe 40`) to keep a 2048-token batch in VRAM:
with `--n-cpu-moe 32` the KV and batch buffers spill into shared memory and prefill falls to 70-90 t/s.
`--n-cpu-moe 40` costs some decode (28-31 short-chat with `--n-cpu-moe 32` at 64K).

**Setup of the official engines:** Strata 0.2.26 used its own pack and engine plus an offline patch of mine (removes
network calls, no engine code) and this fork's Q2_0 MTP draft (the stock Q8_0 draft needs ~2 GB of VRAM); KV, context
and VRAM flags as this fork. PolyStrata: its own runtime (`strata-poly`, which has no RAM-based chunk planner; not
pinned), flags as listed. PolyStrata's decode after 110K was 35 in an
earlier single run and 51 as the median here (not explained).

**Expert profile** (which experts start in VRAM), at a fixed chunk (`--prefill 7168`), one session, order
generic / neutral / real / generic / neutral / real, 2 runs each after a warm-up:

| Profile | Prefill | Decode after |
|---|---|---|
| Neutral (every pair once) | 2,015-2,055 | 54-66 |
| Generic (Strata's 45 prompts only) | 2,038-2,051 | 63-66 |
| Real (45 prompts + 4 summaries; shipped) | 2,033-2,119 | 62-71 |

No measurable difference. (An earlier real/neutral comparison with `--prefill auto` showed +15-20% for the real
profile; the logs show the neutral session had been given 3,328-token chunks and the real ones 4,096, so that was the
chunk-size effect.)

**Cold start:** the first long prompt after switching engines (or after a reboot) is slow on every engine, because the
expert file is not yet in Windows' file cache: this fork and 0.2.26 both dropped to ~800 t/s on that first docs prompt,
then went back to the numbers above.

## Near-full prompts at each context size (single cold runs, code prompts, `--prefill auto`)

| Context / prompt | This fork | Strata 0.2.26 + MTP | PolyStrata BasinKV |
|---|---|---|---|
| 70K / 59K tokens | 1,797 t/s (33 s), 59 decode | 2,061 t/s (29 s), 34 | 1,100 (54 s), 46 |
| 256K / ~245K | **1,761-1,803 (2.3 min), 60** (pinned 5,888; auto: 1,754-1,810) | 1,120-1,136 (3.6 min), 35-38 (pinned 6,400; auto 5,120: 1,053-1,060) | 467 (8.7 min), 32 |
| 512K / 482K | **1,316 (6.1 min), 47** | 992 (8.1 min), 24 | 261 (30.8 min), 41 |
| 900K / 871K (`--kv q4_0`) | 811 (17.9 min), 43 | not tested | not tested |
| 1M (int8 KV) | runs out of RAM on 32 GB (~100 t/s prefill) | not tested | not tested |

Strata 0.2.26 at 512K: a first attempt crawled below 100 t/s with free RAM at 0.2 GB and was stopped by hand. A later
run with the same config and the same startup plan (page cache 12.2 GiB < 15 GiB of experts) kept 0.4-1.6 GB free and
finished at 992 t/s. What differed between the two (most likely what else held RAM at the time) wasn't pinned down.

## Several requests at once (70K context; combined = all new tokens / wall time, 256 new tokens each)

| Slots, all busy | This fork, ~1K prompts | PolyStrata plain, ~1K prompts | This fork, 20K prompts: all done | PolyStrata, 20K: all done |
|---|---|---|---|---|
| 1 | 30 (56 per stream) | 18 (40 per stream) | 15 s | 24 s |
| 2 | 41.5 | 28 | 41 s | 153 s (suspect: 2 prompts took 6x as long as 1 and almost as long as 4; not rerun) |
| 4 | **48** | 35 | **101 s** | 181 s |
| 8 | 14 (out of VRAM) | **79** | 811 s | **345 s** |

Long prompts are read one after another on every engine, so concurrency doesn't speed up 20K-token work. At 256K
context, extra slots run out of VRAM on all three engines (each Strata slot reserves a full-context session);
PolyStrata's BasinKV does not support slots yet. PolyStrata is the better choice for 8 or more parallel users.

## Settings sweeps on this fork (128K, MTP)

| Setting | Result |
|---|---|
| MTP off -> on | decode 40-46 -> 56-82 short, 43 -> 54 after 110K; prefill unchanged |
| `--spec` 2 / 3 / 4 / 5 | probe decode 59.8 / 63.4 / 63.0 / 62.2 - within noise; acceptance 0.90 / 0.73 / 0.67 / 0.68 |
| `STRATA_ROUTE_TAIL_SKIP` 0 / 6 | decode ~58 / ~63-67 after 110K; recall and probe unchanged (prefill measured with `--prefill auto`: 1,666 / 2,045, partly the chunk effect) |
| `STRATA_ROUTE_TAIL_SKIP` 7 (0.2.14 default) / 5 | 65.4 / 71.3 probe decode; 5 costs ~18% prefill; 6 kept |
| `--kv` int8 -> q4_0 | decode +5-15%, prefill -6-10%; int8 kept for precision (q4_0 only for 900K) |
| `--kv-resident 20480` | 110K prefill 1,671 -> 2,019; 256K 549 -> 1,827 |
| Expert profile neutral -> real | no measurable change at a fixed chunk size |
| `--prefill` auto -> pinned (128K: 7168) | ~1,450-2,040 depending on the startup plan -> ~2,050 every time; at 256K pin 5888 (7168 costs ~15%) |

## Which Unsloth quants load

From the GGUF headers of every Unsloth quant and the engine's GPU kernel list. The deciding part is the expert down
projections' type: 0.2.14 had no IQ2 / IQ3 / Q4_K downs; patch 0002 adds them.

| Quant | Patch 0001 only | With patch 0002 |
|---|---|---|
| UD-Q3_K_XL | loads (tested), pack with `--down-q5k` | loads (tested) |
| UD-IQ2_XS, UD-IQ1_M | refused at start-up | **loads (tested)** |
| UD-IQ2_XXS, UD-IQ2_S, UD-IQ2_M, UD-Q2_K_XL, UD-IQ3_XXS, UD-IQ3_S | refused at start-up | should load (untested) |
| UD-IQ4_XS, UD-IQ4_NL, UD-Q4_K_S/M/XL, UD-Q5_K_*, UD-Q6_K*, UD-Q8_K_XL, Q8_0 | should load (`--down-q5k` where downs are Q4_K) | should load (untested) |
| UD-IQ1_S | refused (IQ1_S gate/up) | refused (IQ1_S gate/up) |

Larger quants than Q3_K_XL have a bigger expert file than 32 GB of RAM caches well, so expect them to be slower.

### Tested quants, 128K, MTP + tail skip 6 + real profile, backport build

Each setup: the 6-prompt probe, the 5-needle test at ~95K tokens, then 2 runs on the ~110K code prompt. One session;
the needle request is each quant's first long prompt, so it runs cold (UD-IQ2_XS: 111 s for it, with the GPU near
idle while the expert file was read from the SSD; the runs after it are warm).

| Setup | Probe | Needles | Short-chat decode | Probe decode | Prefill (runs 1 / 2) | Decode after |
|---|---|---|---|---|---|---|
| UD-Q3_K_XL, release build (patch 0001) | 6/6 | 5/5 | 55-61 | - | 2,036 / 2,018 | 62 |
| UD-Q3_K_XL, backport build (0001 + 0002) | 6/6 | 5/5 | 62 | - | 2,037 / 2,052 | 61-63 |
| UD-IQ2_XS | 6/6 | 5/5 | 70-78 | 54-87 | 2,015 / 2,045 | 67-74 |
| UD-IQ1_M | 6/6 | 5/5 | 85-89 | 70-98 | 2,174 / 2,184 | 73-80 |
| UD-IQ2_XS, PolyStrata poly.10 (tuned + BasinKV) | 6/6 | 5/5 | 61-81 | 54-87 | 814 / 822 | 70-81 |
| UD-IQ1_M, PolyStrata poly.10 (tuned + BasinKV) | 6/6 | 5/5 | 74-79 | 64-94 | 796 / 785 | 77-86 |
| UD-IQ2_XS / UD-IQ1_M, Strata 0.2.26 (its own pack) | refused at start-up: "layer 0's experts are IQ2_XS/IQ2_S (ggml types 17/22), which this engine has no GPU kernels for" | | | | | |

At 1-2 bits PolyStrata's decode is about even with this fork's; this fork keeps ~2.5x the prefill.

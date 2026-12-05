"""Build a Qwen4 (40 layers x 256 experts) expert profile from routing traces, with Strata 0.2.14's own tools.

1. Collect traces (one short engine run per prompt; a config with --spec and without --mtp, small --max-context is fine):
     python tools\\collect_profile_traces.py my-trace-config.json traces --mode routing [--corpus prompts.json]
   (run from the Strata folder; the default corpus is bench\\profile_corpus.json, 45 mixed prompts)
2. Mix them into a profile:
     python path\\to\\make_profile_qwen4.py <Strata folder> traces expert-profile-40x256-qwen4.bin [--summaries-from N]

Every trace counts the same (make_profile_mix.py normalises each); traces numbered N and up (--summaries-from, e.g. long
document summaries added after the 45 default prompts) get weight 2, as make_profile_mix.py's notes recommend.
make_profile.py is written for 48 x 512 models, so its sizes are set to Qwen4's here."""
import argparse
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("strata_dir")
ap.add_argument("trace_dir")
ap.add_argument("out")
ap.add_argument("--summaries-from", type=int, default=45)
a = ap.parse_args()

sys.path.insert(0, str(Path(a.strata_dir) / "tools"))
import make_profile as mp  # noqa: E402

mp.N_LAYER, mp.N_EXPERT = 40, 256
import make_profile_mix as mix  # noqa: E402

traces = sorted(Path(a.trace_dir).glob("c*.trace"))
if not traces:
    sys.exit(f"no c*.trace files in {a.trace_dir}")
specs = [f"{t}:{2.0 if int(t.stem[1:]) >= a.summaries_from else 1.0}" for t in traces]
sys.argv = ["make_profile_mix.py", *specs, "--out", a.out, "--n-expert", "256"]
mix.main()

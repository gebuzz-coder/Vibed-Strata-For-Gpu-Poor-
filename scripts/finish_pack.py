"""Finish a Qwen4 pack for Strata 0.2.14 after `tools/iq_pack.py --compat-bf16 --down-q5k`.

    python finish_pack.py <pack dir>

1. experts.bin: iq_pack writes the in-file MTP block's experts as a 41st layer at the end; the engine checks the file
   against the 40-layer table in native_experts.txt, so the file is cut to that size (only the trailing MTP layer goes).
2. tokenizer/chat_template.jinja: Qwen4's template uses `{% generation %}` (a Hugging Face training marker, a no-op for
   inference) that 0.2.14's server can't parse; the two tags are removed (the original is kept as .orig).
3. expert-profile-40x256.bin: a neutral expert profile for 40 layers x 256 experts (every pair once, interleaved across
   the layers), the same format as Strata's setup_config.neutral_profile_if_other_shape writes.
"""
import os, re, struct, sys
from pathlib import Path

pack = Path(sys.argv[1])

# 1. experts.bin size
lines = [l.split() for l in (pack / "native_experts.txt").read_text().splitlines() if l and not l.startswith("#")]
head = (pack / "native_experts.txt").read_text().splitlines()[0]
n_expert = int(re.search(r"n_expert (\d+)", head).group(1))
want = max(int(l[3]) + int(l[4]) * n_expert for l in lines)        # offset + blob * n_expert of the last layer listed
eb = pack / "experts.bin"
if eb.exists():
    have = eb.stat().st_size
    if have > want:
        os.truncate(eb, want)
        print(f"experts.bin: {have} -> {want} bytes (trailing MTP layer removed)")
    elif have == want:
        print("experts.bin: already the right size")
    else:
        sys.exit(f"experts.bin is {have} bytes but the table needs {want}: re-run iq_pack")
else:
    print("no experts.bin (did you pass --down-q5k to iq_pack?)")

# 2. chat template
tpl = pack / "tokenizer" / "chat_template.jinja"
s = tpl.read_text(encoding="utf-8")
n = len(re.findall(r"{%-?\s*(end)?generation\s*-?%}", s))
if n:
    (tpl.with_suffix(".jinja.orig")).write_text(s, encoding="utf-8")
    tpl.write_text(re.sub(r"{%-?\s*(end)?generation\s*-?%}", "", s), encoding="utf-8")
print(f"chat template: {n} generation tag(s) removed")

# 3. neutral expert profile
n_layer = len(lines)
out = pack / f"expert-profile-{n_layer}x{n_expert}.bin"
ranked = [(layer, e) for e in range(n_expert) for layer in range(n_layer)]
table = [[-1] * n_expert for _ in range(n_layer)]
for slot, (layer, e) in enumerate(ranked):
    table[layer][e] = slot
with open(out, "wb") as f:
    f.write(b"STRP" + struct.pack("<5I", 1, n_layer, n_expert, len(ranked), len(ranked)))
    for layer, e in ranked:
        f.write(struct.pack("<HH", layer, e))
    for layer in range(n_layer):
        f.write(struct.pack("<%di" % n_expert, *table[layer]))
print(f"{out.name}: {len(ranked)} pairs")

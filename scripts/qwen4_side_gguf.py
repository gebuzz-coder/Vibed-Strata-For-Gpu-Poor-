"""Side GGUF for Qwen4-35B-A3B on Strata 0.2.14 (q4_lite).

llama.cpp's converter merges the GDN input projection into one tensor:
    attn_qkv_gate [n_embd, conv_channels + value_dim]
Strata's native kernels look up attn_qkv and attn_gate by name, so this writes them back as two tensors in a small
side GGUF (~0.8 GB). Rows of a quantized tensor are independent (each row is whole blocks), so the slices are the
file's own bytes: nothing is requantized, and the script checks every slice byte for byte after writing.

The side file carries general.architecture and the qwen4exp.* keys (Strata validates every dense shard without split
numbering as a model of its own) and no split.* / tokenizer keys.

    pip install gguf numpy
    python qwen4_side_gguf.py <Qwen4-35B-A3B-...-00001-of-00002.gguf> <pack dir>\\qwen4-side-qkvgate.gguf [--gguf-py DIR]
"""
import argparse, sys

ap = argparse.ArgumentParser()
ap.add_argument("shard1", help="the model's first GGUF shard (Unsloth layout)")
ap.add_argument("out", help="the side GGUF to write")
ap.add_argument("--gguf-py", help="a folder holding llama.cpp's gguf-py package, if not installed with pip")
a = ap.parse_args()
if a.gguf_py:
    sys.path.insert(0, a.gguf_py)
import numpy as np  # noqa: E402
from gguf import GGUFReader, GGUFWriter, GGUFValueType  # noqa: E402

r = GGUFReader(a.shard1)
md = {f.name: f for f in r.fields.values()}
arch = str(bytes(md["general.architecture"].parts[-1]), "utf-8")
assert arch == "qwen4exp", arch
value_dim = int(md["qwen4exp.ssm.inner_size"].parts[-1][0])

w = GGUFWriter(a.out, arch)
for name, f in md.items():
    if not name.startswith("qwen4exp."):
        continue
    t = f.types[0]
    if t == GGUFValueType.ARRAY:
        w.add_key_value(name, f.contents(), GGUFValueType.ARRAY, sub_type=f.types[1])
    else:
        w.add_key_value(name, f.contents(), t)

n = 0
for t in r.tensors:
    if not t.name.endswith(".attn_qkv_gate.weight"):
        continue
    ne1 = int(t.shape[1])
    data = np.asarray(t.data)
    assert data.dtype == np.uint8 and data.shape[0] == ne1, (t.name, data.shape)
    conv = ne1 - value_dim
    for name, rows in ((t.name.replace(".attn_qkv_gate.", ".attn_qkv."), data[:conv]),
                       (t.name.replace(".attn_qkv_gate.", ".attn_gate."), data[conv:])):
        w.add_tensor(name, np.ascontiguousarray(rows), raw_dtype=t.tensor_type)
        n += 1
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print(f"{a.out}: {n} tensors (value_dim {value_dim})")

r2 = GGUFReader(a.out)
by = {t.name: t for t in r2.tensors}
for t in r.tensors:
    if t.name.endswith(".attn_qkv_gate.weight"):
        cut = int(t.shape[1]) - value_dim
        src = np.asarray(t.data)
        assert np.array_equal(np.asarray(by[t.name.replace("qkv_gate", "qkv")].data), src[:cut])
        assert np.array_equal(np.asarray(by[t.name.replace("qkv_gate", "gate")].data), src[cut:])
print("read-back OK: every slice byte-identical to the source rows")

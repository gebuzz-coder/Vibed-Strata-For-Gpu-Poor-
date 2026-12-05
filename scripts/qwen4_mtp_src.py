"""Qwen4 MTP draft layer -> the source format of Strata 0.2.14's tools/mtp_pack.py.

Strata's mtp_pack.py reads the HF checkpoint's 31 `mtp.*` tensors as raw BF16 files + mtp-manifest.json. This rebuilds
those 31 tensors from Unsloth's MTP GGUF (`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`, block blk.40) by undoing llama.cpp's
converter (conversion/qwen4exp.py + qwen.py):
  - nextn.eh_proj = cat([fc_embedding, fc_hidden], dim=1)          -> split the input columns
  - indexer q_proj + k_proj (from index_qk_proj)                     -> concatenate
  - hc_{attn,ffn}_down_inject = [input_mix_weight_down | block_inject] -> split at the last hc (4) rows
  - ffn_gate_exps + ffn_up_exps (from gate_up_proj)                  -> concatenate gate then up
  - every *norm.weight (and the indexer layernorms) got +1           -> subtract 1 (Strata's MTP pack stores raw HF
                                                                      values; tools/mtp_rt.py adds the 1 back)
Q8_0 sources are dequantized to float32 and rounded to BF16.

    pip install gguf numpy
    python qwen4_mtp_src.py <mtp-Qwen4-35B-A3B-Q8_0.gguf> <out dir> [--gguf-py DIR]
then (in the patched Strata 0.2.14 tree):
    python tools/mtp_pack.py --src <out dir> --experts q2_0 --out <dir>/mtp-q2_0.gguf
    python tools/mtp_rt.py --gguf <dir>/mtp-q2_0.gguf --out <dir>/rt
    copy data/draft_vocab.bin into <dir>/rt
"""
import argparse, hashlib, json, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("mtp_gguf"); ap.add_argument("out")
ap.add_argument("--gguf-py", help="a folder holding llama.cpp's gguf-py package, if not installed with pip")
_a = ap.parse_args()
if _a.gguf_py:
    sys.path.insert(0, _a.gguf_py)
import numpy as np  # noqa: E402
from gguf import GGUFReader  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

src, out = _a.mtp_gguf, Path(_a.out)
out.mkdir(parents=True, exist_ok=True)
r = GGUFReader(src)
T = {t.name: t for t in r.tensors}
B = "blk.40."
HC = int([f for f in r.fields.values() if f.name == "qwen4exp.hyper_connection.count"][0].contents()) if any(
    f.name == "qwen4exp.hyper_connection.count" for f in r.fields.values()) else 4


def f32(name):
    """The tensor as float32 in numpy (HF/row-major) order: GGUF ne [ne0, ne1, ...] -> array shape [..., ne1, ne0]."""
    t = T[B + name]
    shape = [int(x) for x in reversed(t.shape)]
    if t.tensor_type.name == "F32":
        a = np.asarray(t.data, dtype=np.float32)
    elif t.tensor_type.name == "BF16":
        a = (np.asarray(t.data).view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    else:
        a = dequantize(np.asarray(t.data), t.tensor_type)
    return np.asarray(a, dtype=np.float32).reshape(shape)


def norm(name):
    return f32(name) - 1.0      # undo the converter's +1 (Gemma-style zero-centred gamma)


eh = f32("nextn.eh_proj.weight")                       # (n_embd out, 2*n_embd in)
H = eh.shape[0]
qp, kp = f32("indexer.q_proj.weight"), f32("indexer.k_proj.weight")
ad, fd = f32("hc_attn_down_inject.weight"), f32("hc_ffn_down_inject.weight")   # (lr + hc, hc_dim)
LR = ad.shape[0] - HC
gate, up = f32("ffn_gate_exps.weight"), f32("ffn_up_exps.weight")              # (E, ff, H)

tensors = {
    "mtp.fc_embedding.weight": eh[:, :H],
    "mtp.fc_hidden.weight": eh[:, H:],
    "mtp.pre_fc_norm_embedding.weight": norm("nextn.enorm.weight"),
    "mtp.pre_fc_norm_hidden.weight": norm("nextn.hnorm.weight"),
    "mtp.hyper_connection_mixer.hc_norm.weight": norm("nextn.hc_head_norm.weight"),
    "mtp.hyper_connection_mixer.input_mix_weight_down.weight": f32("nextn.hc_head_down.weight"),
    "mtp.hyper_connection_mixer.input_mix_weight_up.weight": f32("nextn.hc_head_up.weight"),
    "mtp.layers.0.attn_hyper_connection.hc_norm.weight": norm("hc_attn_norm.weight"),
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight": ad[:LR],
    "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight": ad[LR:],
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight": f32("hc_attn_up.weight"),
    "mtp.layers.0.mlp_hyper_connection.hc_norm.weight": norm("hc_ffn_norm.weight"),
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight": fd[:LR],
    "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight": fd[LR:],
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight": f32("hc_ffn_up.weight"),
    "mtp.layers.0.mlp.experts.gate_up_proj": np.concatenate([gate, up], axis=1),          # (E, 2*ff, H)
    "mtp.layers.0.mlp.experts.down_proj": f32("ffn_down_exps.weight"),                     # (E, H, ff)
    "mtp.layers.0.mlp.gate.weight": f32("ffn_gate_inp.weight"),
    "mtp.layers.0.mlp.shared_expert.gate_proj.weight": f32("ffn_gate_shexp.weight"),
    "mtp.layers.0.mlp.shared_expert.up_proj.weight": f32("ffn_up_shexp.weight"),
    "mtp.layers.0.mlp.shared_expert.down_proj.weight": f32("ffn_down_shexp.weight"),
    "mtp.layers.0.mlp.shared_expert_gate.weight": f32("ffn_gate_inp_shexp.weight").reshape(1, -1),
    "mtp.layers.0.self_attn.indexer.index_qk_proj.weight": np.concatenate([qp, kp], axis=0),
    "mtp.layers.0.self_attn.indexer.q_layernorm.weight": norm("indexer.q_norm.weight"),
    "mtp.layers.0.self_attn.indexer.k_layernorm.weight": norm("indexer.k_norm.weight"),
    "mtp.layers.0.self_attn.q_norm.weight": norm("attn_q_norm.weight"),
    "mtp.layers.0.self_attn.k_norm.weight": norm("attn_k_norm.weight"),
    "mtp.layers.0.self_attn.q_proj.weight": f32("attn_q.weight"),
    "mtp.layers.0.self_attn.k_proj.weight": f32("attn_k.weight"),
    "mtp.layers.0.self_attn.v_proj.weight": f32("attn_v.weight"),
    "mtp.layers.0.self_attn.o_proj.weight": f32("attn_output.weight"),
}
assert len(tensors) == 31, len(tensors)

manifest = []
for name, a in tensors.items():
    a = np.ascontiguousarray(a, dtype=np.float32)
    u = a.view(np.uint32)
    bf = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")          # float32 -> BF16, round to nearest even
    fn = name.replace(".", "_") + ".bf16"
    bf.tofile(out / fn)
    manifest.append({"name": name, "dtype": "BF16", "shape": list(a.shape), "file": fn,
                     "sha256": hashlib.sha256(bf.tobytes()).hexdigest()})
    print(f"{name:66s} {list(a.shape)}")
(out / "mtp-manifest.json").write_text(json.dumps(manifest, indent=1))
print(f"{len(manifest)} tensors -> {out}  (n_embd {H}, hc_lr {LR}, hc {HC})")

#!/usr/bin/env python3
"""ZONOS3-Mini mmproj with its generator matrices (codebook heads and embeddings, the codec's transformer) stored as
F16 or Q8_0 instead of F32, for the voice benchmark. Everything else (speaker encoder, voices, 1-D tensors, metadata)
is copied as is.   PYTHONPATH=<llama.cpp>/gguf-py python mmproj_convert.py in.gguf out.gguf f16|q8_0"""
import sys

import numpy as np
import gguf

src, dst, kind = sys.argv[1], sys.argv[2], sys.argv[3]
qtype = {"f16": gguf.GGMLQuantizationType.F16, "q8_0": gguf.GGMLQuantizationType.Q8_0}[kind]
r = gguf.GGUFReader(src)
arch = r.fields[gguf.Keys.General.ARCHITECTURE].contents()
w = gguf.GGUFWriter(dst, arch)
for f in r.fields.values():
    if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."):
        continue
    vt = f.types[0]
    w.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)


def convert(t) -> bool:
    return (t.name.startswith("a.gen.") and not t.name.endswith(".bias") and t.tensor_type == gguf.GGMLQuantizationType.F32 and len(t.data.shape) == 2
            and t.data.shape[-1] % 32 == 0 and t.data.shape[0] > 1)


n = 0
for t in r.tensors:
    if convert(t):
        data = np.asarray(t.data, dtype=np.float32)
        if qtype == gguf.GGMLQuantizationType.F16:
            w.add_tensor(t.name, data.astype(np.float16))
        else:
            w.add_tensor(t.name, gguf.quants.quantize(data, qtype), raw_dtype=qtype)
        n += 1
    else:
        w.add_tensor(t.name, np.asarray(t.data), raw_dtype=t.tensor_type)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(f"{dst}: {n} tensors as {kind}")

"""Turn float16 weights that feed DEQUANTIZE ops into float32 constants and drop those DEQUANTIZE ops.

LiteRT exports often store weights as float16 constants followed by DEQUANTIZE to float32. Samsung's Exynos NPU
compiler (Exynos AI LiteCore 1.2.0) crashes while generating such graphs; with the weights already in float32 the graph
is the same math. Small models only (the output must stay under the 2 GB flatbuffer limit).

Usage: fp16_weights_to_fp32.py SOURCE.tflite OUTPUT.tflite
"""
import sys

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.interpreter import Interpreter, OpResolverType

src, dst = sys.argv[1], sys.argv[2]
data = open(src, "rb").read()
model = schema.ModelT.InitFromPackedBuf(data, 0)
codes = model.operatorCodes
DEQ = schema.BuiltinOperator.DEQUANTIZE
# Tensor data stored after the flatbuffer (buffer offset/size) moves inside it; the output stays under 2 GB.
for buf in model.buffers:
    if buf.offset and buf.offset > 1:
        buf.data = np.frombuffer(data[buf.offset:buf.offset + buf.size], dtype=np.uint8)
        buf.offset, buf.size = 0, 0

converted = 0
for graph in model.subgraphs:
    keep, rename = [], {}
    for op in graph.operators:
        c = codes[op.opcodeIndex]
        if max(c.builtinCode, c.deprecatedBuiltinCode) == DEQ:
            src_t = graph.tensors[op.inputs[0]]
            buf = model.buffers[src_t.buffer]
            if src_t.type == schema.TensorType.FLOAT16 and buf.data is not None and len(buf.data):
                values = np.frombuffer(bytes(buf.data), dtype=np.float16).astype(np.float32)
                out_t = graph.tensors[op.outputs[0]]
                new = schema.BufferT(); new.data = np.frombuffer(values.tobytes(), dtype=np.uint8)
                model.buffers.append(new)
                out_t.buffer = len(model.buffers) - 1
                converted += 1
                continue  # the DEQUANTIZE output is now a constant
        keep.append(op)
    graph.operators = keep
print(f"converted {converted} float16 weights to float32", flush=True)

def pack():
    builder = flatbuffers.Builder(64 * 1024 * 1024)
    builder.Finish(model.Pack(builder), b"TFL3")
    return bytes(builder.Output())


total = sum(len(b.data) for b in model.buffers if b.data is not None)
if total < 1_800_000_000:
    open(dst, "wb").write(pack())
else:
    # Over the 2 GB flatbuffer limit: store buffers of 1 MB or more after the flatbuffer (offset/size), 64-byte aligned.
    outside = [(b, bytes(b.data)) for b in model.buffers if b.data is not None and len(b.data) >= 1 << 20]
    for b, raw in outside:
        b.data, b.offset, b.size = None, 1, len(raw)  # placeholder offset: the field must exist for a same-size repack
    size = len(pack())
    position = (size + 63) // 64 * 64
    for b, raw in outside:
        b.offset = position
        position = (position + len(raw) + 63) // 64 * 64
    packed = pack()
    assert len(packed) == size, (len(packed), size)
    with open(dst, "wb") as f:
        f.write(packed)
        for b, raw in outside:
            f.write(b"\0" * (b.offset - f.tell()))
            f.write(raw)
    print(f"stored {len(outside)} buffers after the flatbuffer ({size} bytes)", flush=True)

rng = np.random.default_rng(5)
a = Interpreter(model_path=src, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
b = Interpreter(model_path=dst, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
for key in a.get_signature_list():
    ra, rb = a.get_signature_runner(key), b.get_signature_runner(key)
    feed = {n: (rng.standard_normal(d["shape"]).astype(d["dtype"]) * 0.5 if np.issubdtype(d["dtype"], np.floating)
                else np.zeros(d["shape"], d["dtype"])) for n, d in ra.get_input_details().items()}
    oa, ob = ra(**feed), rb(**feed)
    print(f"  {key}: max |diff| {max(float(np.abs(oa[k] - ob[k]).max()) for k in oa):.3e}", flush=True)
print("FP32_DONE", flush=True)

"""Inline every STABLEHLO_COMPOSITE op of a .tflite into its decomposition, for NPU compilers that reject composites.

LiteRT exports wrap patterns such as odml.group_norm, odml.rms_norm, odml.swiglu and odml.rope in composite ops whose
body is a separate decomposition subgraph. Some NPU compiler plugins (Samsung Exynos; Google Tensor for odml.swiglu;
MediaTek for some graphs) reject the composite op itself ("Unsupported composite operator", "unsupported composite op",
"Unlegalized op: 206"). Inlining replaces each composite with the decomposition's own ops, which is the same math.

Usage: inline_composites.py SOURCE.tflite OUTPUT.tflite
Handles files above 2 GB whose tensor data is stored after the flatbuffer (buffer offset/size), like
parakeet_npu/make_fp16_safe.py. Checks the result against the source on the CPU for every signature (random inputs).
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
COMPOSITE = schema.BuiltinOperator.STABLEHLO_COMPOSITE


def code(op):
    c = codes[op.opcodeIndex]
    return max(c.builtinCode, c.deprecatedBuiltinCode)


def as_list(values):
    return [] if values is None else [int(v) for v in values]


inlined = 0
targets = set()
for graph_index, graph in enumerate(model.subgraphs):
    # Repeat until no composite is left: a decomposition can itself contain composites.
    while any(code(op) == COMPOSITE for op in graph.operators):
        new_ops = []
        for op in graph.operators:
            if code(op) != COMPOSITE:
                new_ops.append(op)
                continue
            body_index = op.builtinOptions2.decompositionSubgraphIndex
            targets.add(body_index)
            body = model.subgraphs[body_index]
            mapping = {}
            for k, t in enumerate(as_list(body.inputs)):
                mapping[t] = as_list(op.inputs)[k]
            for k, t in enumerate(as_list(body.outputs)):
                if t in mapping:  # an input passed straight through: the composite output must still be written
                    continue
                mapping[t] = as_list(op.outputs)[k]
            for t_index, tensor in enumerate(body.tensors):
                if t_index in mapping:
                    continue
                copy = schema.TensorT()
                for field in vars(tensor):
                    setattr(copy, field, getattr(tensor, field))
                copy.name = (tensor.name or b"") + f"__inl{inlined}".encode()
                graph.tensors.append(copy)
                mapping[t_index] = len(graph.tensors) - 1
            for body_op in body.operators:
                clone = schema.OperatorT()
                for field in vars(body_op):
                    setattr(clone, field, getattr(body_op, field))
                clone.inputs = np.array([mapping[i] if i >= 0 else -1 for i in as_list(body_op.inputs)], np.int32)
                clone.outputs = np.array([mapping[i] for i in as_list(body_op.outputs)], np.int32)
                if body_op.intermediates is not None:
                    clone.intermediates = np.array([mapping[i] for i in as_list(body_op.intermediates)], np.int32)
                new_ops.append(clone)
            inlined += 1
        graph.operators = new_ops

# Drop the decomposition subgraphs when nothing else points at them and they all come after the kept ones.
referenced = set()
for graph in model.subgraphs:
    for op in graph.operators:
        opts = op.builtinOptions
        for attr in ("thenSubgraphIndex", "elseSubgraphIndex", "condSubgraphIndex", "bodySubgraphIndex",
                     "subgraphIndex", "decompositionSubgraphIndex"):
            if opts is not None and hasattr(opts, attr):
                referenced.add(getattr(opts, attr))
for sig in model.signatureDefs or []:
    referenced.add(sig.subgraphIndex)
drop = sorted(targets - referenced)
if drop and min(drop) > max(i for i in range(len(model.subgraphs)) if i not in drop):
    model.subgraphs = [g for i, g in enumerate(model.subgraphs) if i not in set(drop)]
print(f"inlined {inlined} composites; dropped {len(drop)} decomposition subgraphs; {len(model.subgraphs)} left", flush=True)


def pack():
    builder = flatbuffers.Builder(64 * 1024 * 1024)
    builder.Finish(model.Pack(builder), b"TFL3")
    return bytes(builder.Output())


external = [b for b in model.buffers if b.offset and b.offset > 1]
if external:
    start = min(b.offset for b in external)
    size = len(pack())
    new_start = (size + 63) // 64 * 64
    for b in external:
        b.offset += new_start - start
    for g in model.subgraphs:
        for o in g.operators:
            if getattr(o, "largeCustomOptionsOffset", 0):
                o.largeCustomOptionsOffset += new_start - start
    packed = pack()
    assert len(packed) == size, (len(packed), size)
    with open(dst, "wb") as f:
        f.write(packed)
        f.write(b"\0" * (new_start - size))
        f.write(data[start:])
else:
    open(dst, "wb").write(pack())

# Check: same outputs as the source on the CPU for every signature.
rng = np.random.default_rng(3)
a = Interpreter(model_path=src, num_threads=8, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
b = Interpreter(model_path=dst, num_threads=8, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
for key in a.get_signature_list():
    ra, rb = a.get_signature_runner(key), b.get_signature_runner(key)
    feed = {}
    for name, d in ra.get_input_details().items():
        if np.issubdtype(d["dtype"], np.floating):
            feed[name] = rng.standard_normal(d["shape"]).astype(d["dtype"]) * 0.5
        elif d["dtype"] == np.bool_:
            feed[name] = np.ones(d["shape"], np.bool_)
        else:
            feed[name] = np.zeros(d["shape"], d["dtype"])
    oa, ob = ra(**feed), rb(**feed)
    worst = max(float(np.abs(oa[k].astype(np.float64) - ob[k].astype(np.float64)).max()) for k in oa)
    print(f"  {key}: max |diff| {worst:.3e} over {len(oa)} outputs", flush=True)
print("INLINE_DONE", flush=True)

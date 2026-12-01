"""Split the LTX VAE decoder ONNX at an up_block boundary into two graphs with the same tensor names
(so the existing quantization encodings still apply). Picks the boundary that best balances conv MACs.
Usage: python split_vae.py in.onnx  (writes <name>_part0/1.onnx next to it)"""
import sys, os, re, onnx
from onnx import shape_inference, helper

src = sys.argv[1]
m = onnx.load(src, load_external_data=False)
mi = shape_inference.infer_shapes(m)
shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(mi.graph.value_info) + list(mi.graph.output) + list(mi.graph.input)}
init = {i.name: list(i.dims) for i in m.graph.initializer}
nodes = m.graph.node
def blockname(n):
    r = re.match(r"/decoder/(up_blocks\.\d+|mid_block|conv_in)", n.name)
    return r.group(1) if r else "tail"
order = []
macs = {}
for n in nodes:
    b = blockname(n)
    if b not in order: order.append(b)
    if n.op_type == "Conv" and n.input[0] in shapes and n.output[0] in shapes:
        # Output elements x input channels x 27 (3x3x3 kernels); enough to balance the halves.
        o = shapes[n.output[0]]; i = shapes[n.input[0]]
        el = 1
        for d in o[1:]: el *= max(d, 1)
        macs[b] = macs.get(b, 0) + el * max(i[1], 1) * 27
print("blocks", [(b, round(macs.get(b, 0) / 1e9, 1)) for b in order])
ups = [b for b in order if b.startswith("up_blocks.")]
total = sum(macs.values())
best = None
for b in ups[1:]:
    first = order.index(b)
    left = sum(macs.get(x, 0) for x in order[:first])
    score = max(left, total - left)
    if best is None or score < best[0]: best = (score, b, left)
cut_block = best[1]
print("cut before", cut_block, "left GMAC", round(best[2] / 1e9, 1), "of", round(total / 1e9, 1))
# Tensor flowing into cut_block from earlier blocks (excluding temb-derived ones).
produced_before = {}
seen_cut = False
for n in nodes:
    if blockname(n) == cut_block: seen_cut = True
    if not seen_cut:
        for o in n.output: produced_before[o] = n
cands = []
for n in nodes:
    if blockname(n) in order[order.index(cut_block):]:
        for i in n.input:
            if i in produced_before and i not in cands: cands.append(i)
# temb-derived tensors are rank <= 2 or shaped [1, C, 1, 1, 1]; the activation is the big rank-5 one.
def size(t):
    s = shapes.get(t, []); p = 1
    for d in s: p *= max(d, 1)
    return p
cut = max(cands, key=size)
others = [c for c in cands if c != cut]
print("cut tensor", cut, shapes.get(cut), "other crossings", [(c, shapes.get(c)) for c in others])
# Weights stay in the source's external data file: parts are written next to the source and point at it
# (a >2 GB model can't be serialized in one proto for the extractor).
from onnx.utils import Extractor
ex = Extractor(m)
def missing(model, ins):
    have = set(ins) | {i.name for i in model.graph.initializer}
    for n in model.graph.node:
        for i in n.input:
            if i and i not in have: return i
        have.update(n.output)
# Small crossings (constants, temb-derived tensors) are recomputed in part1 when they don't depend on z,
# so the halves only pass the one activation tensor.
p1 = ex.extract_model([cut, "temb"], ["video"])
if missing(p1, [cut, "temb"]):
    print("part1 can't recompute", missing(p1, [cut, "temb"]), "- passing the crossings")
    p1 = ex.extract_model([cut, "temb"] + others, ["video"])
need = [i.name for i in p1.graph.input if i.name != "temb"]
p0 = ex.extract_model(["z", "temb"], need)
for model, ins in ((p0, ["z", "temb"]), (p1, [i.name for i in p1.graph.input])):
    if missing(model, ins): raise SystemExit(f"part needs {missing(model, ins)}")
# Static batch 1 on the cut tensor (the converter rejects a dynamic dimension on a graph input).
for model in (p0, p1):
    for v in list(model.graph.input) + list(model.graph.output):
        for d in v.type.tensor_type.shape.dim:
            if not d.HasField("dim_value") or d.dim_value == 0:
                d.dim_value = 1
for name, p in (("part0", p0), ("part1", p1)):
    stem = os.path.basename(src)[:-len(".onnx")]
    f = os.path.join(os.path.dirname(os.path.abspath(src)), f"{stem}_{name}.onnx")
    onnx.save_model(p, f)
    print(name, len(p.graph.node), "nodes", [i.name for i in p.graph.input], [o.name for o in p.graph.output])

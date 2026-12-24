"""Makes the Auto-AVSR decoder several times faster without changing its output.

The published file processes the whole video again for every candidate sentence at every step. That part never
changes, so this cuts the network in two: 'prepare' runs once per clip, 'step' runs for each new word piece.
"""
import onnx
from onnx import TensorProto, helper

from utils.downloads import path_of
from utils.logging_config import get_logger

log = get_logger("lipread.models")


def split_decoder():
    """Returns the paths of (prepare, step). They are made once, next to the downloaded file."""
    source = path_of("avsr_decoder")
    prepare, step = source.with_name(source.stem + ".prepare.onnx"), source.with_name(source.stem + ".step.onnx")
    if prepare.exists() and step.exists():
        return prepare, step
    model = onnx.load(str(source))
    graph = model.graph
    project = [n for n in graph.node if "memory" in n.input]
    outputs = {n.output[0] for n in project}
    bias = [n for n in graph.node if outputs & set(n.input)]
    if len(project) != 12 or any(n.op_type != "MatMulNBits" for n in project) or any(n.op_type != "Add" for n in bias):
        raise RuntimeError("The decoder file has an unexpected layout")
    names = [n.output[0] for n in bias]                         # keys and values of the 6 attention layers
    weights = {i.name: i for i in graph.initializer}
    used = {i for n in project + bias for i in n.input if i in weights}
    info = lambda name, dims: helper.make_tensor_value_info(name, TensorProto.FLOAT, dims)              # noqa: E731

    first = helper.make_graph(project + bias, "prepare", [info("memory", [1, "frames", 768])],
                              [info(f"kv_{i}", [1, "frames", 768]) for i in range(len(names))],
                              [weights[u] for u in used])
    for i, name in enumerate(names):
        first.node.append(helper.make_node("Identity", [name], [f"kv_{i}"]))

    keep = [n for n in graph.node if n.output[0] not in outputs | set(names)]
    head = [helper.make_node("Shape", ["ys"], ["ys_shape"]),
            helper.make_node("Gather", ["ys_shape", "zero"], ["batch"], axis=0),
            helper.make_node("Concat", ["batch", "one", "one"], ["wide"], axis=0)]
    head += [helper.make_node("Expand", [f"kv_{i}", "wide"], [name]) for i, name in enumerate(names)]
    left = {i for n in keep for i in n.input}
    extra = [helper.make_tensor("zero", TensorProto.INT64, [1], [0]), helper.make_tensor("one", TensorProto.INT64, [1], [1])]
    second = helper.make_graph(head + keep, "step", [i for i in graph.input if i.name == "ys"] +
                               [info(f"kv_{i}", [1, "frames", 768]) for i in range(len(names))], list(graph.output),
                               [w for n, w in weights.items() if n in left] + extra)
    for g, path in ((first, prepare), (second, step)):
        part = path.with_suffix(".part")
        onnx.save(helper.make_model(g, opset_imports=model.opset_import, ir_version=model.ir_version), str(part))
        part.replace(path)
    log.info("decoder prepared")
    return prepare, step

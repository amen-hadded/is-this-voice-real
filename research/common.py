"""Paths and small tools shared by the scripts of the study."""

import os
from pathlib import Path

RATE = 16000
WINDOW = 64600  # 4.04 s, the length AASIST was made for
# Three entries of the LibriVox catalogue lead to one voice, and two of them to the same recording.
# Noticed after the training: they stay in it, but nothing is measured on them.
ONE_VOICE = ("es-2438", "es-2262", "es-3074")
# the collections that each of the three committees of wide.py leaves out, on top of the fold of our own voices with the same number
AWAY = (("ASVspoof2021_DF", "CD-ADD", "DFADD"), ("ASVspoof5", "CFAD", "SCDF"), ("CVoiceFake_small", "EmoSpoofTTS", "LibriSeVoc", "RuASD"))
# the detectors that also say "probably". On recent voices such an answer of the two others was right half of the time, see live.py
LEANING = ("xl", "max")
DATA = Path(os.environ.get("VOICECHECK_DATA", Path.home() / "voicecheck-data"))
CARD = 3 * 2**30  # memory that a program may use on the graphics card


def gentle(floor: int = 2**30) -> None:
    """Long calculations leave the computer usable: lower priority than the other programs, and a limit on the memory.

    On Windows a program and those it starts can take together at most half of the memory that was free. Beyond that
    they stop with an error. They also stop when other programs leave less than `floor` free, 1 GB for a calculation and
    less for a download, which needs almost nothing. Three trials side by side once asked for twice what was free, and
    the computer restarted. With GPU=1, what is kept on the graphics card comes on top: Windows counts it as well.
    """
    if os.name != "nt":
        os.nice(10)
        return
    import ctypes
    import subprocess
    import sys
    import threading
    import time
    from ctypes import c_size_t, c_uint32, c_uint64, c_void_p

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = kernel.CreateJobObjectW.restype = c_void_p
    kernel.SetPriorityClass.argtypes = [c_void_p, c_uint32]
    kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)
    if "VOICECHECK_LIMITED" in os.environ:  # started by a program that already has a limit
        return
    if "OPENBLAS_NUM_THREADS" not in os.environ and os.path.isfile(sys.argv[0]):
        # NumPy would keep memory for every core of the processor, sometimes more than this limit. It only reads this
        # when it starts, so the program starts again
        os.environ["OPENBLAS_NUM_THREADS"] = "2"
        raise SystemExit(subprocess.call([sys.executable, *sys.orig_argv[1:]]))

    class Memory(ctypes.Structure):
        _fields_ = [("size", c_uint32), ("load", c_uint32), *((name, c_uint64) for name in ("total", "free", "f1", "f2", "f3", "f4", "f5"))]

    class Limits(ctypes.Structure):  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        _fields_ = [("t1", c_uint64), ("t2", c_uint64), ("flags", c_uint32), ("w1", c_size_t), ("w2", c_size_t), ("many", c_uint32), ("cores", c_size_t),
                    ("priority", c_uint32), ("order", c_uint32), ("files", c_uint64 * 6), ("each", c_size_t), ("all", c_size_t), ("p1", c_size_t), ("p2", c_size_t)]

    memory = Memory(size=ctypes.sizeof(Memory))
    kernel.GlobalMemoryStatusEx(ctypes.byref(memory))
    limits, job = Limits(flags=0x2200, all=memory.free // 2 + (os.environ.get("GPU") == "1") * CARD), kernel.CreateJobObjectW(None, None)
    kernel.SetInformationJobObject.argtypes = [c_void_p, ctypes.c_int, c_void_p, c_uint32]
    kernel.AssignProcessToJobObject.argtypes = [c_void_p, c_void_p]
    if not kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)) or not kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess()):
        raise SystemExit(f"could not limit the memory of this program (error {ctypes.get_last_error()})")
    os.environ["VOICECHECK_LIMITED"] = f"{limits.all / 2**30:.1f} GB"

    kernel.SetProcessWorkingSetSize.argtypes = [c_void_p, c_size_t, c_size_t]

    def watch() -> None:
        while memory.free > floor:
            time.sleep(2)
            # what was read from large files goes back to Windows, which counts it as used otherwise
            kernel.SetProcessWorkingSetSize(kernel.GetCurrentProcess(), c_size_t(-1).value, c_size_t(-1).value)
            kernel.GlobalMemoryStatusEx(ctypes.byref(memory))
        print(f"stopped: less than {floor / 2**30:g} GB of memory was free", flush=True)
        os._exit(1)  # the programs it started stop with it

    threading.Thread(target=watch, daemon=True).start()


def to_onnx(network, sound, target: Path, output: str) -> None:
    """Write a PyTorch network as an ONNX file that takes `audio`, any number of windows at once."""
    import inspect

    import torch

    older = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}  # recent versions changed the default converter
    torch.onnx.export(network, (sound,), str(target), opset_version=17, input_names=["audio"], output_names=[output],
                      dynamic_axes={"audio": {0: "batch"}, output: {0: "batch"}}, **older)


def any_length(path: Path) -> None:
    """Let the file take sounds shorter than a window. Nothing inside depends on their length, only what the file declares."""
    import onnx

    model = onnx.load(str(path))
    model.graph.input[0].type.tensor_type.shape.dim[1].dim_param = "samples"
    onnx.save(model, str(path))


def convert(network, target: Path, keep: tuple = (), blocks: bool = False, short: bool = False) -> None:
    """Write a finished detector, check it against PyTorch, then store its big tables on 8 bits, or on 4 with `blocks`.

    With `short`, it also takes sounds shorter than a window, and it is checked on one second too.
    """
    import numpy as np
    import onnxruntime
    import torch

    sound = torch.randn(2, WINDOW, generator=torch.Generator().manual_seed(0)) * 0.05
    target.parent.mkdir(parents=True, exist_ok=True)
    sounds = [sound, sound[:, :RATE]] if short else [sound]
    with torch.no_grad():
        expected = [network(x).numpy() for x in sounds]
        to_onnx(network, sound, target, "scores")
    if short:
        any_length(target)

    def gap() -> float:
        session = onnxruntime.InferenceSession(str(target), providers=["CPUExecutionProvider"])
        return max(float(np.abs(session.run(None, {"audio": x.numpy()})[0] - y).max()) for x, y in zip(sounds, expected))

    before = gap()
    if before > 0.01:
        target.unlink()
        raise SystemExit(f"the converted model does not give the same scores (gap {before:.3f}), it was not kept")
    shrink(target, keep, blocks)
    print(f"{target}: {target.stat().st_size / 1e6:.1f} MB, largest gap with PyTorch: {before:.0e} after the conversion, {gap():.2f} once the weights are smaller")


def pack(x):
    """Lines cut into blocks of 32 numbers on 4 bits, each block with its own scale: (small, scales). `unpack` in xlsr.py does the opposite."""
    import numpy as np

    parts = x.reshape(len(x), -1, 32)
    largest = np.take_along_axis(parts, np.abs(parts).argmax(-1, keepdims=True), -1)
    scales = np.where(largest != 0, largest / -8, 1).astype(np.float32)
    pairs = (np.round(parts / scales) + 8).clip(0, 15).astype(np.uint8)
    return pairs[..., ::2] | pairs[..., 1::2] << 4, scales[..., 0]


def shrink(path: Path, keep: tuple = (), blocks: bool = False) -> None:
    """Store the big tables of an ONNX file on 8 bits, about four times smaller. The calculation stays on 32 bits.

    Each output of a layer has its own scale. Tables whose name contains a word of `keep` are left as they are.
    With `blocks`, for the networks published on 4 bits: the tables that multiply go back on 4 bits, and stay so in
    memory, and the others go on 16 bits. Nothing is lost.
    """
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(str(path))
    graph, tables, nodes = model.graph, [], []
    readers = {name: node for node in graph.node for name in node.input}
    for table in graph.initializer:
        if table.data_type != onnx.TensorProto.FLOAT or np.prod(table.dims) < 10_000 or len(table.dims) < 2 or any(word in table.name for word in keep):
            tables.append(table)
            continue
        x, reader = numpy_helper.to_array(table), readers[table.name]
        if blocks and reader.op_type == "MatMul" and reader.input[1] == table.name and len(x) % 32 == 0:
            small, scales = pack(x.T)
            tables += [numpy_helper.from_array(small, table.name + ".small"), numpy_helper.from_array(scales.ravel(), table.name + ".scale")]
            reader.op_type, reader.domain = "MatMulNBits", "com.microsoft"
            reader.input[:] = [reader.input[0], table.name + ".small", table.name + ".scale"]
            reader.attribute.extend(helper.make_attribute(name, value) for name, value in (("K", x.shape[0]), ("N", x.shape[1]), ("bits", 4), ("block_size", 32), ("accuracy_level", 4)))
            continue
        if blocks:
            tables.append(numpy_helper.from_array(x.astype(np.float16), table.name + ".small"))
            nodes.append(helper.make_node("Cast", [table.name + ".small"], [table.name], to=onnx.TensorProto.FLOAT))
            continue
        axis = 0 if reader.op_type == "Conv" else x.ndim - 1
        scale = np.abs(x).max(axis=tuple(i for i in range(x.ndim) if i != axis)) / 127
        scale = np.where(scale > 0, scale, 1).astype(np.float32)
        small = np.round(x / scale.reshape([-1 if i == axis else 1 for i in range(x.ndim)])).astype(np.int8)
        tables += [numpy_helper.from_array(small, table.name + ".small"), numpy_helper.from_array(scale, table.name + ".scale")]
        nodes.append(helper.make_node("DequantizeLinear", [table.name + ".small", table.name + ".scale"], [table.name], axis=axis))
    nodes += list(graph.node)
    del graph.initializer[:], graph.node[:]
    graph.initializer.extend(tables)
    graph.node.extend(nodes)
    if blocks:
        model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    onnx.checker.check_model(model)
    onnx.save(model, str(path))

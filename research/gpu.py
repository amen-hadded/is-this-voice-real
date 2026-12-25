"""Run an ONNX file on the graphics card with nothing to install, on Windows.

Windows 11 ships ONNX Runtime and DirectML for its own use. This file calls that library
directly. It only computes, it cannot train.

    network = Network("backbone12.onnx", device=0)
    layers = network(audio)          # one input and one output, both float32

    python research/gpu.py backbone12.onnx 0                # speed, and gap with the processor
    network = Network(half("pellav2.6.onnx"), device=1)     # for a network whose tables are on 4 or 8 bits
"""

import ctypes
import os
import sys
from ctypes import POINTER, byref, c_char_p, c_int, c_int64, c_size_t, c_void_p, c_wchar_p
from pathlib import Path

import numpy as np

FUNCTION = getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE)  # `half` also serves on systems that have no DirectML
SYSTEM = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
VERSION = 17
# place of each function in the table returned by the library (onnxruntime_c_api.h)
PLACES = {
    "message": 2, "environment": 3, "session": 7, "run": 9, "options": 10, "sequential": 13, "no_pattern": 17,
    "quiet": 22, "optimise": 23, "input_name": 36, "output_name": 37, "tensor": 49, "data": 51, "dimensions": 61,
    "shape": 62, "describe": 65, "cpu": 69, "allocator": 78, "free_status": 93, "free_value": 96, "free_shape": 99,
}


class Base(ctypes.Structure):
    _fields_ = [("get", FUNCTION(POINTER(c_void_p), ctypes.c_uint32)), ("version", FUNCTION(c_char_p))]


class Network:
    def __init__(self, path: str | Path, device: int = 0):
        library = ctypes.WinDLL(str(SYSTEM / "onnxruntime.dll"))
        library.OrtGetApiBase.restype = POINTER(Base)
        self.table = library.OrtGetApiBase().contents.get(VERSION)
        if not self.table:
            raise OSError("this version of Windows has an older ONNX Runtime")
        environment, options = c_void_p(), c_void_p()
        self.call("environment", c_int(3), c_char_p(b"voicecheck"), byref(environment))
        self.call("options", byref(options))
        self.call("no_pattern", options)  # both settings are required by DirectML
        self.call("sequential", options, c_int(0))
        self.call("optimise", options, c_int(99))
        append = library.OrtSessionOptionsAppendExecutionProvider_DML
        append.restype, append.argtypes = c_void_p, [c_void_p, c_int]
        self.check(append(options, device))
        self.session, self.memory, allocator = c_void_p(), c_void_p(), c_void_p()
        self.call("session", environment, c_wchar_p(str(path)), options, byref(self.session))
        self.call("cpu", c_int(1), c_int(0), byref(self.memory))
        self.call("allocator", byref(allocator))
        names = c_char_p(), c_char_p()
        self.call("input_name", self.session, c_size_t(0), allocator, byref(names[0]))
        self.call("output_name", self.session, c_size_t(0), allocator, byref(names[1]))
        self.names = [(c_char_p * 1)(name.value) for name in names]

    def call(self, name: str, *arguments) -> None:
        self.check(FUNCTION(c_void_p, *(type(a) if not isinstance(a, type(byref(c_int()))) else c_void_p for a in arguments))(self.table[PLACES[name]])(*arguments))

    def release(self, name: str, thing) -> None:
        FUNCTION(None, c_void_p)(self.table[PLACES[name]])(thing)

    def check(self, status) -> None:
        if status:
            message = FUNCTION(c_char_p, c_void_p)(self.table[PLACES["message"]])(status)
            self.release("free_status", status)
            raise OSError(message.decode("utf-8", "replace"))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, np.float32)
        shape = (c_int64 * x.ndim)(*x.shape)
        given, found, about, count = c_void_p(), c_void_p(), c_void_p(), c_size_t()
        self.call("tensor", self.memory, c_void_p(x.ctypes.data), c_size_t(x.nbytes), shape, c_size_t(x.ndim), c_int(1), byref(given))
        try:
            self.call("run", self.session, c_void_p(), self.names[0], (c_void_p * 1)(given), c_size_t(1), self.names[1], c_size_t(1), byref(found))
            self.call("describe", found, byref(about))
            self.call("dimensions", about, byref(count))
            sizes = (c_int64 * count.value)()
            self.call("shape", about, sizes, count)
            data = c_void_p()
            self.call("data", found, byref(data))
            out = np.ctypeslib.as_array(ctypes.cast(data, POINTER(ctypes.c_float)), tuple(sizes)).copy()
            self.release("free_shape", about)
            self.release("free_value", found)
        finally:
            self.release("free_value", given)
        return out


def half(path: str | Path) -> Path:
    """Write a copy of an ONNX file with its tables of 4 or 8 bits on 16 bits, and multiply them on 16 bits too.

    The library of Windows does not know small tables. On 32 bits, loading them takes more than a gigabyte of the memory of
    the computer. Here they go one by one to a file next to the network, which is read from the disk. The other tables
    stay as they are: those that measure the spectrum of a sound meet numbers too large for 16 bits.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from xlsr import unpack

    path = Path(path)
    target, beside = path.with_suffix(".half.onnx"), path.with_suffix(".half.bin")
    if target.exists():
        return target
    model = onnx.load(str(path))
    if not any(node.op_type == "MatMulNBits" for node in model.graph.node):
        return path
    graph, nodes, gone = model.graph, [], set()
    tables = {table.name: table for table in graph.initializer}
    with beside.open("wb") as file:
        for node in graph.node:
            if node.op_type != "MatMulNBits":
                nodes.append(node)
                continue
            sound, name, scale = node.input
            table, scales = (numpy_helper.to_array(tables[one]) for one in (name, scale))
            scales = scales.reshape(len(table), -1)
            eight = next(one.i for one in node.attribute if one.name == "bits") == 8
            table = ((table.astype(np.float32) - 128) * scales[..., None]).reshape(len(table), -1) if eight else unpack(table, scales)
            raw = np.ascontiguousarray(table.T, np.float16)
            gone |= {name, scale}
            small = TensorProto(name=name + ".half", data_type=TensorProto.FLOAT16, dims=raw.shape, data_location=TensorProto.EXTERNAL)
            file.write(b"\0" * (-file.tell() % 4096))
            for key, value in (("location", beside.name), ("offset", file.tell()), ("length", raw.nbytes)):
                small.external_data.add(key=key, value=str(value))
            file.write(raw.tobytes())
            graph.initializer.append(small)
            out = node.output[0]
            nodes += [helper.make_node("Cast", [sound], [out + ".in"], to=TensorProto.FLOAT16), helper.make_node("MatMul", [out + ".in", small.name], [out + ".half"]), helper.make_node("Cast", [out + ".half"], [out], to=TensorProto.FLOAT)]
    kept = [table for table in graph.initializer if table.name not in gone]
    del graph.initializer[:], graph.node[:]
    graph.initializer.extend(kept)
    graph.node.extend(nodes)
    standard = [one for one in model.opset_import if not one.domain]
    del model.opset_import[:]
    model.opset_import.extend(standard)
    onnx.save(model, str(target))
    return target


if __name__ == "__main__":
    import time

    import onnxruntime

    path, device = sys.argv[1], int(sys.argv[2])
    x = np.random.default_rng(0).normal(0, 0.05, (8, 64600)).astype(np.float32)
    began = time.time()
    network = Network(path, device)
    out = network(x)
    print(f"device {device}: ready in {time.time() - began:.1f} s, output {out.shape}")
    began, n = time.time(), 0
    while time.time() - began < 5:
        network(x)
        n += len(x)
    print(f"{n / (time.time() - began):.0f} windows/s")
    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    expected = session.run(None, {session.get_inputs()[0].name: x})[0]
    print(f"largest gap with the processor: {np.abs(out - expected).max():.1e} (values up to {np.abs(expected).max():.1f})")

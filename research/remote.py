"""Read a few clips of a public collection without fetching its files, and count every byte.

The collections used here are Parquet files on Hugging Face: groups of a hundred clips or more. Two
places of a group can be read cheaply. The beginning gives its first clip, for the price of a few
seconds of sound instead of a file of 500 MB. Any other place gives a piece of some clip when the
sounds are stored as FLAC, because a FLAC file is a list of short frames that can be read alone.
"""

import io
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import RATE  # noqa: E402
from get_data import CONNECTION, note, reserve  # noqa: E402

REQUEST = 2_500  # rough cost of asking, on top of the content


def number(data: bytes, i: int) -> tuple[int, int]:
    """A number written on 7 bits per byte, and the place after it."""
    value = shift = 0
    while True:
        value |= (data[i] & 127) << shift
        shift, i = shift + 7, i + 1
        if data[i - 1] < 128:
            return value, i


def header(data: bytes, i: int = 0) -> tuple[dict, int]:
    """The description of a page, as {field: value}, and the place after it (a Thrift structure in compact form)."""
    found, field = {}, 0
    while data[i]:
        kind, jump = data[i] & 15, data[i] >> 4
        i += 1
        if jump:
            field += jump
        else:
            field, i = number(data, i)
            field = field >> 1 ^ -(field & 1)
        if kind in (1, 2):
            found[field] = kind == 1
        elif kind in (4, 5, 6):
            value, i = number(data, i)
            found[field] = value >> 1 ^ -(value & 1)
        elif kind == 8:
            size, i = number(data, i)
            i += size
        elif kind == 12:
            found[field], i = header(data, i)
        else:
            raise ValueError(f"unexpected field of type {kind}")
    return found, i + 1


def expand(data: bytes, i: int = 0) -> bytes:
    """Undo Snappy on a page that may be cut: stop where the data stops."""
    total, i = number(data, i)
    out = bytearray()
    try:
        while i < len(data) and len(out) < total:
            tag, i = data[i], i + 1
            if tag & 3 == 0:
                size = tag >> 2
                if size >= 60:
                    extra = size - 59
                    size, i = int.from_bytes(data[i : i + extra], "little"), i + extra
                out += data[i : i + size + 1]
                i += size + 1
                continue
            if tag & 3 == 1:
                size, back, i = (tag >> 2 & 7) + 4, (tag >> 5) << 8 | data[i], i + 1
            else:
                extra = 2 if tag & 3 == 2 else 4
                size, back, i = (tag >> 2) + 1, int.from_bytes(data[i : i + extra], "little"), i + extra
            for _ in range(size):
                out.append(out[-back])
    except IndexError:  # cut in the middle of an instruction
        pass
    return bytes(out)


def begin(column) -> int:
    """Where the first values of a column are written."""
    return column.dictionary_page_offset or column.data_page_offset


def first(data: bytes, count: int = 1, packed: bool = True) -> list[bytes]:
    """The first texts or files of the page that starts here. The last one may be cut."""
    about, i = header(data)
    page, found = data[i : i + about[3]], []
    # a page of data starts with a list that says which values are there; a dictionary has none
    if about[1] == 3:  # second kind of page: the size of this list is in the header, and the list is never compressed
        page, packed = page[about[8][5] + about[8][6] :], packed and about[8].get(7, True)
    page = expand(page) if packed else page
    i = 4 + struct.unpack_from("<I", page)[0] if about[1] == 0 else 0
    while i + 4 <= len(page) and len(found) < count:
        size = struct.unpack_from("<I", page, i)[0]
        found.append(page[i + 4 : i + 4 + size])
        i += 4 + size
    return found


def controls(bits: int, rule: int) -> list[int]:
    table = []
    for value in range(256):
        value <<= bits - 8
        for _ in range(8):
            value = (value << 1 ^ (rule if value >> bits - 1 else 0)) & (1 << bits) - 1
        table.append(value)
    return table


SHORT, LONG = controls(8, 0x07), controls(16, 0x8005)  # the control numbers of a FLAC frame: after its header, at its end
SPEEDS = {4: 8000, 5: 16000, 6: 22050, 7: 24000, 8: 32000, 9: 44100, 10: 48000}
DEPTHS = {4: 16, 6: 24}


def frame(data: bytes, i: int) -> tuple | None:
    """(place, sampling rate, channels, bits, samples, rank) of the FLAC frame that starts here, if there is one."""
    size, speed, channels, depth = data[i + 2] >> 4, data[i + 2] & 15, data[i + 3] >> 4, data[i + 3] >> 1 & 7
    if speed not in SPEEDS or depth not in DEPTHS or channels > 10 or data[i + 3] & 1 or size not in (6, 7, *range(8, 16)):
        return None
    k, lead = i + 5, data[i + 4]
    rank = lead
    if lead >= 192:  # the rank of the frame is written like a letter in UTF-8
        extra = 7 - (lead ^ 255).bit_length()
        rank = lead & (1 << 6 - extra) - 1
        for _ in range(extra):
            rank, k = rank << 6 | data[k] & 63, k + 1
    elif lead >= 128:
        return None
    if size in (6, 7):
        samples, k = int.from_bytes(data[k : k + size - 5], "big") + 1, k + size - 5
    else:
        samples = 256 << size - 8
    control = 0
    for byte in data[i:k]:
        control = SHORT[control ^ byte]
    return (i, SPEEDS[speed], channels + 1 if channels < 8 else 2, DEPTHS[depth], samples, rank) if control == data[k] else None


def middle(data: bytes) -> bytes:
    """The longest run of frames of one clip in a piece taken anywhere in a group of FLAC files, as a FLAC file."""
    data = data.replace(b"\xf4\xff\xff", b"")  # Snappy leaves such data as it is, with this mark every 64 kB
    frames, i = [], data.find(b"\xff\xf8")
    while 0 <= i < len(data) - 20:
        if found := frame(data, i):
            frames.append(found)
        i = data.find(b"\xff\xf8", i + 1)
    runs = [[]]
    for one, following in zip(frames, frames[1:]):
        if runs[-1] and (one[5] != runs[-1][-1][5] + 1 or one[1:4] != runs[-1][-1][1:4]):
            runs.append([])
        control, end = 0, following[0]
        for byte in data[one[0] : end - 2]:
            control = LONG[control >> 8 ^ byte] ^ control << 8 & 0xFFFF
        if control == int.from_bytes(data[end - 2 : end], "big"):
            runs[-1].append((*one, end))
        else:  # damaged, or last frame of a file
            runs.append([])
    best = max(runs, key=len)
    if not best:
        return b""
    _, speed, channels, depth, samples, *_ = best[0]
    about = struct.pack(">HH", samples, samples) + bytes(6) + (speed << 44 | channels - 1 << 41 | depth - 1 << 36).to_bytes(8, "big") + bytes(16)
    return b"fLaC\x80\x00\x00\x22" + about + data[best[0][0] : best[-1][-1]]


def decode(file: bytes) -> np.ndarray:
    """What can be heard of a file that may be cut."""
    command = ["ffmpeg", "-nostdin", "-loglevel", "quiet", "-i", "pipe:0", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "pipe:1"]
    done = subprocess.run(command, input=file, capture_output=True)
    return np.frombuffer(done.stdout, np.float32)


class Remote:
    """One distant file, read through small requests. Every request is counted."""

    def __init__(self, session, url: str, name: str):
        self.session, self.url, self.name = session, url, name
        reserve(2 * CONNECTION)
        note(f"{name}, connections", 2 * CONNECTION)

    def get(self, span: str, size: int) -> bytes:
        reserve(size + REQUEST)
        answer = self.session.get(self.url, headers={"Range": f"bytes={span}"}, timeout=40, stream=True)
        if answer.status_code != 206:  # never accept the whole file
            answer.close()
            note(f"{self.name}, refused", REQUEST)
            raise OSError(f"{self.name}: no partial download ({answer.status_code})")
        content = answer.content
        note(f"{self.name}, bytes {span}", len(content) + REQUEST)
        self.url = answer.url  # the direct address, good for an hour
        return content

    def groups(self, kept: Path):
        """The table of contents of a Parquet file, at its end. `kept` is a copy on this computer."""
        if not kept.exists():
            size = struct.unpack("<I", self.get("-8", 8)[:4])[0]
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_bytes(self.get(f"-{size + 8}", size + 8))
        return contents(kept)


def contents(kept: Path):
    import pyarrow.parquet as parquet

    return parquet.ParquetFile(io.BytesIO(b"PAR1" + kept.read_bytes())).metadata  # pyarrow only reads the end

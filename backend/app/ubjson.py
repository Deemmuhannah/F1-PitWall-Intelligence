"""Minimal UBJSON reader for XGBoost's raw booster serialization.

Used only by the model loader's compatibility path (see model_loader.py).
It decodes the exact bytes stored in the exported joblib bundle; it does not
alter any tree, split or leaf value.
"""

import struct

_NUM = {"i": ">b", "U": ">B", "I": ">h", "l": ">i", "L": ">q", "d": ">f", "D": ">d"}


class _Reader:
    def __init__(self, buf):
        self.b = bytes(buf)
        self.i = 0

    def _take(self, n):
        v = self.b[self.i:self.i + n]
        self.i += n
        return v

    def _marker(self):
        c = chr(self.b[self.i])
        self.i += 1
        return c

    def _peek(self):
        return chr(self.b[self.i])

    def _num(self, t):
        fmt = _NUM[t]
        return struct.unpack(fmt, self._take(struct.calcsize(fmt)))[0]

    def _len(self):
        return self._num(self._marker())

    def value(self, t=None):
        t = t or self._marker()
        if t in _NUM:
            return self._num(t)
        if t == "Z":
            return None
        if t == "T":
            return True
        if t == "F":
            return False
        if t == "S":
            return self._take(self._len()).decode("utf-8")
        if t == "{":
            return self._obj()
        if t == "[":
            return self._arr()
        raise ValueError(f"Unsupported UBJSON marker {t!r} at byte {self.i}")

    def _obj(self):
        out = {}
        while self._peek() != "}":
            key = self._take(self._len()).decode("utf-8")
            out[key] = self.value()
        self.i += 1
        return out

    def _arr(self):
        if self._peek() == "$":
            self.i += 1
            typ = self._marker()
            if self._marker() != "#":
                raise ValueError("Typed UBJSON array without count")
            n = self._len()
            return [self.value(typ) for _ in range(n)]
        if self._peek() == "#":
            self.i += 1
            n = self._len()
            return [self.value() for _ in range(n)]
        out = []
        while self._peek() != "]":
            out.append(self.value())
        self.i += 1
        return out


def loads(buf):
    r = _Reader(buf)
    doc = r.value()
    if r.i != len(r.b):
        raise ValueError(f"Trailing bytes in UBJSON buffer ({r.i} of {len(r.b)} parsed)")
    return doc

"""Minimal pure-Python TFRecord + tf.train.Example reader (no TensorFlow needed)."""
import struct
import numpy as np


def _read_varint(buf, pos):
    result = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            break
        shift += 7
    return result, pos


def _iter_fields(buf):
    """Yield (field_number, wire_type, value) for a protobuf message."""
    pos = 0
    n = len(buf)
    while pos < n:
        key, pos = _read_varint(buf, pos)
        field_num = key >> 3
        wire_type = key & 0x7
        if wire_type == 0:            # varint
            val, pos = _read_varint(buf, pos)
        elif wire_type == 1:          # fixed64
            val = buf[pos:pos + 8]
            pos += 8
        elif wire_type == 2:          # length-delimited
            length, pos = _read_varint(buf, pos)
            val = buf[pos:pos + length]
            pos += length
        elif wire_type == 5:          # fixed32
            val = buf[pos:pos + 4]
            pos += 4
        else:
            raise ValueError(f"unsupported wire type {wire_type}")
        yield field_num, wire_type, val


def _decode_packed_varints(buf):
    out = []
    pos = 0
    n = len(buf)
    while pos < n:
        v, pos = _read_varint(buf, pos)
        out.append(v)
    return out


def parse_example(serialized):
    """Return dict[str, dict] with 'int64' / 'float' / 'bytes' keys."""
    features = {}
    for fnum, _, fval in _iter_fields(serialized):
        if fnum != 1:
            continue
        # fval is the Features message; each of its field-1 entries is one
        # element of the `map<string, Feature> feature` field.
        for _, _, entry_bytes in _iter_fields(fval):
            key = None
            feat_bytes = None
            for en, _, eval_ in _iter_fields(entry_bytes):
                if en == 1:
                    key = eval_.decode("utf-8")
                elif en == 2:
                    feat_bytes = eval_
            if key is None or feat_bytes is None:
                continue
            entry = {"int64": None, "float": None, "bytes": None}
            for fn, wt, fv in _iter_fields(feat_bytes):
                if fn == 3:      # Int64List
                    vals = []
                    for ln, lwt, lv in _iter_fields(fv):
                        if ln == 1:
                            if lwt == 2:
                                vals.extend(_decode_packed_varints(lv))
                            elif lwt == 0:
                                vals.append(lv)
                    entry["int64"] = vals
                elif fn == 2:    # FloatList
                    raw = b""
                    for ln, lwt, lv in _iter_fields(fv):
                        if ln == 1:
                            raw += lv
                    # zero-copy view; callers should .copy() if they mutate
                    entry["float"] = np.frombuffer(raw, dtype="<f4")
                elif fn == 1:    # BytesList
                    vals = []
                    for ln, lwt, lv in _iter_fields(fv):
                        if ln == 1 and lwt == 2:
                            vals.append(lv)
                    entry["bytes"] = vals
            features[key] = entry
    return features


def iter_records(path):
    with open(path, "rb") as f:
        while True:
            header = f.read(8)
            if not header:
                break
            if len(header) != 8:
                raise RuntimeError("truncated record header")
            (length,) = struct.unpack("<Q", header)
            f.read(4)
            data = f.read(length)
            f.read(4)
            if len(data) != length:
                raise RuntimeError("truncated record payload")
            yield data

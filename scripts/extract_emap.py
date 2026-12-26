#!/usr/bin/env python3
"""Extract the emap matrix (512x512 float32) from inswapper_128_fp16.onnx.

The emap is the last graph initializer. This script is for local
verification only: emap.bin is a derived model weight (non-commercial
license) and must NOT be committed to the public repo or bundled in the
IPA. The app extracts it at runtime from the downloaded model instead
(FaceSwap/Core/EmapExtractor.swift, same logic).

Usage:
    python3 scripts/extract_emap.py path/to/inswapper_128_fp16.onnx [out.bin]

No third-party deps: minimal protobuf wire-format reader.
"""
import struct
import sys


def read_varint(buf, pos):
    result = 0
    shift = 0
    while pos < len(buf):
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if byte & 0x80 == 0:
            return result, pos
        shift += 7
        if shift >= 64:
            raise ValueError("varint too long")
    raise ValueError("truncated varint")


def fields(buf, number, wire_type):
    """All length-delimited payloads for `number`."""
    out = []
    pos = 0
    while pos < len(buf):
        tag, pos = read_varint(buf, pos)
        field_number, wt = tag >> 3, tag & 7
        if wt == 0:
            _, pos = read_varint(buf, pos)
        elif wt == 2:
            length, pos = read_varint(buf, pos)
            payload = buf[pos:pos + length]
            if len(payload) != length:
                raise ValueError("truncated length-delimited field")
            if field_number == number and wt == wire_type:
                out.append(payload)
            pos += length
        elif wt == 5:
            pos += 4
        elif wt == 1:
            pos += 8
        else:
            raise ValueError(f"unsupported wire type {wt}")
    return out


def varint_field(buf, number):
    pos = 0
    while pos < len(buf):
        tag, pos = read_varint(buf, pos)
        field_number, wt = tag >> 3, tag & 7
        if wt == 0:
            value, pos = read_varint(buf, pos)
            if field_number == number:
                return value
        elif wt == 2:
            length, pos = read_varint(buf, pos)
            pos += length
        elif wt == 5:
            pos += 4
        elif wt == 1:
            pos += 8
        else:
            raise ValueError(f"unsupported wire type {wt}")
    return None


def varint_fields(buf, number):
    """All varint (wire type 0) values for `number`."""
    out = []
    pos = 0
    while pos < len(buf):
        tag, pos = read_varint(buf, pos)
        field_number, wt = tag >> 3, tag & 7
        if wt == 0:
            value, pos = read_varint(buf, pos)
            if field_number == number:
                out.append(value)
        elif wt == 2:
            length, pos = read_varint(buf, pos)
            pos += length
        elif wt == 5:
            pos += 4
        elif wt == 1:
            pos += 8
        else:
            raise ValueError(f"unsupported wire type {wt}")
    return out


def packed_varints(buf):
    out, pos = [], 0
    while pos < len(buf):
        value, pos = read_varint(buf, pos)
        out.append(value)
    return out


def extract_emap(model_bytes):
    """Return emap as list of 512*512 floats (row-major)."""
    graph = fields(model_bytes, 7, 2)
    if not graph:
        raise ValueError("ModelProto.graph (field 7) not found")
    initializers = fields(graph[0], 5, 2)
    if not initializers:
        raise ValueError("no graph initializers")
    last = initializers[-1]
    # dims is repeated int64: may be packed (wire 2) or one varint each (wire 0).
    dims = []
    for payload in fields(last, 1, 2):
        dims.extend(packed_varints(payload))
    if not dims:
        dims = varint_fields(last, 1)
    data_type = varint_field(last, 2)
    if dims != [512, 512] or data_type != 1:
        raise ValueError(f"last initializer dims={dims} type={data_type}, expected [512,512] float32")
    raw = fields(last, 9, 2)
    if not raw or len(raw[0]) != 512 * 512 * 4:
        raise ValueError("emap raw_data missing or wrong size")
    return list(struct.unpack("<%df" % (512 * 512), raw[0]))


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    with open(sys.argv[1], "rb") as fh:
        emap = extract_emap(fh.read())
    mean = sum(emap) / len(emap)
    var = sum((v - mean) ** 2 for v in emap) / len(emap)
    print(f"emap: 512x512 float32 mean={mean:.6f} std={var ** 0.5:.6f} "
          f"min={min(emap):.4f} max={max(emap):.4f}")
    if len(sys.argv) > 2:
        with open(sys.argv[2], "wb") as fh:
            fh.write(struct.pack("<%df" % len(emap), *emap))
        print(f"wrote {sys.argv[2]} (do not commit: derived model weight)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

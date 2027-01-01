import json
import os
import struct

DTYPE_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "U16": 2, "I16": 2, "F16": 2, "BF16": 2, "U32": 4, "I32": 4, "F32": 4, "U64": 8, "I64": 8, "F64": 8}


def parse_header(data):
    if len(data) < 8:
        raise ValueError("file is too short to be safetensors")
    header_len = struct.unpack("<Q", data[:8])[0]
    if header_len <= 0 or 8 + header_len > len(data):
        raise ValueError("truncated or invalid safetensors header")
    try:
        header = json.loads(data[8:8 + header_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid safetensors header JSON") from exc
    if not isinstance(header, dict):
        raise ValueError("safetensors header must be an object")
    return header, 8 + header_len


def tensor_stats(name, info):
    shape = info.get("shape", [])
    if not isinstance(shape, list) or not all(isinstance(x, int) and x >= 0 for x in shape):
        raise ValueError("tensor {} has invalid shape".format(name))
    dtype = info.get("dtype", "unknown")
    count = 1
    for dim in shape:
        count *= dim
    bytes_per = DTYPE_BYTES.get(dtype, 0)
    return {"name": name, "dtype": dtype, "shape": shape, "parameters": count, "bytes": count * bytes_per, "offsets": info.get("data_offsets", info.get("offsets"))}


def inspect_bytes(data):
    header, data_start = parse_header(data)
    metadata = header.get("__metadata__", {})
    tensors = []
    for name, info in sorted(header.items()):
        if name == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise ValueError("tensor {} metadata must be an object".format(name))
        tensors.append(tensor_stats(name, info))
    total_params = sum(x["parameters"] for x in tensors)
    total_bytes = sum(x["bytes"] for x in tensors)
    by_dtype = {}
    for tensor in tensors:
        item = by_dtype.setdefault(tensor["dtype"], {"tensors": 0, "parameters": 0, "bytes": 0})
        item["tensors"] += 1
        item["parameters"] += tensor["parameters"]
        item["bytes"] += tensor["bytes"]
    return {"metadata": metadata, "data_start": data_start, "tensor_count": len(tensors), "parameters": total_params, "estimated_bytes": total_bytes, "estimated_gib": total_bytes / (1024 ** 3), "by_dtype": by_dtype, "tensors": tensors}


def inspect_file(path):
    with open(path, "rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError("file is too short to be safetensors")
        length = struct.unpack("<Q", prefix)[0]
        if length > min(100_000_000, size - 8):
            raise ValueError("invalid or oversized safetensors header")
        report = inspect_bytes(prefix + handle.read(length))
    report["path"] = path
    report["file_size"] = size
    return report


def summarize(report):
    return {"tensor_count": report["tensor_count"], "parameters": report["parameters"], "estimated_gib": round(report["estimated_gib"], 3), "dtypes": sorted(report["by_dtype"])}

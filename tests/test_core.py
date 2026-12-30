import json
import struct
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from safetensors_lens.core import inspect_bytes, parse_header, tensor_stats

class SafeTests(unittest.TestCase):
    def make_file(self):
        header = json.dumps({"x":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"__metadata__":{"format":"pt"}}).encode()
        return struct.pack("<Q", len(header)) + header + b"\0" * 16

    def test_parse(self):
        report = inspect_bytes(self.make_file())
        self.assertEqual(report["parameters"], 4)
        self.assertEqual(report["estimated_bytes"], 16)
        self.assertEqual(report["metadata"]["format"], "pt")

    def test_reject_short(self):
        with self.assertRaises(ValueError):
            parse_header(b"bad")

    def test_tensor_stats(self):
        self.assertEqual(tensor_stats("x", {"dtype":"F16","shape":[3],"offsets":[0,6]})["bytes"], 6)

    def test_cli_tensor_offsets(self):
        import contextlib, io, tempfile
        from safetensors_lens.cli import main
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "model")
            path.write_bytes(self.make_file())
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                main(["inspect", str(path), "--tensors"])
            self.assertEqual(json.loads(out.getvalue())["tensors"][0]["offsets"], [0, 16])

    def test_reject_non_object(self):
        with self.assertRaises(ValueError):
            inspect_bytes(struct.pack("<Q", 2) + b"[]")

if __name__ == "__main__":
    unittest.main()

# safetensors-lens

Inspect safetensors files without dependencies: metadata, tensor shapes, dtypes, parameter counts and memory use.

![CI](https://github.com/piolpro/safetensors-lens/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

`safetensors-lens` reads the safetensors header directly and reports architecture-relevant tensor statistics without loading torch, numpy or the tensor payload into memory.

## Features

- Parses safetensors JSON headers
- Reports dtype, shape, parameter count and byte size
- Aggregates tensors by dtype and name prefix
- Validates malformed/truncated headers
- JSON and concise text output

## Install

```bash
pip install .
```

For development, clone the repository and run it directly:

```bash
python -m pip install -e .
```

## Quick start

```bash
safetensors-lens inspect model.safetensors
safetensors-lens inspect model.safetensors --json report.json
```

## Test

```bash
python -m unittest discover -s tests -v
```

The core library uses only the Python standard library unless explicitly documented otherwise.

## License

MIT. See [LICENSE](LICENSE).

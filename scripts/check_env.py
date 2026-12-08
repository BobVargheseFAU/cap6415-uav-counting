r"""Confirms the Python environment is ready for training.

Prints the Python and PyTorch versions, whether PyTorch can use the GPU,
and runs one small calculation on the GPU to prove it really works.
The same text is saved to logs/env_check.txt so it can be read later.

Run it with:  .venv\Scripts\python.exe scripts\check_env.py
"""
import platform
import sys
from pathlib import Path

lines = [f"Python      : {platform.python_version()} ({sys.executable})"]
ok = False
try:
    import torch
    import torchvision

    lines.append(f"PyTorch     : {torch.__version__}")
    lines.append(f"torchvision : {torchvision.__version__}")
    lines.append(f"CUDA build  : {torch.version.cuda}")
    lines.append(f"GPU visible : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        lines.append(f"GPU name    : {props.name}")
        lines.append(f"GPU memory  : {props.total_memory / 1024**3:.1f} GB")
        # A real calculation on the GPU: "visible" alone does not prove it works.
        x = torch.rand(2000, 2000, device="cuda")
        total = (x @ x).sum().item()
        lines.append(f"GPU test    : passed (result {total:.3e})")
        ok = True
    else:
        lines.append("GPU test    : skipped, PyTorch cannot see a GPU")
except Exception as exc:  # report the problem in the same format as the rest
    lines.append(f"ERROR       : {type(exc).__name__}: {exc}")

report = "\n".join(lines)
print(report)

log_dir = Path(__file__).resolve().parent.parent / "logs"
log_dir.mkdir(exist_ok=True)
(log_dir / "env_check.txt").write_text(report + "\n", encoding="utf-8")

sys.exit(0 if ok else 1)

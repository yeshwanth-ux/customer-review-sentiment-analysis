"""Verify pinned dependencies and the project Jupyter kernel without reading data."""

import importlib
import json
from importlib.metadata import version
from pathlib import Path
import sys

from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager


ROOT = Path(__file__).resolve().parents[1]
KERNEL_NAME = "customer-review-sentiment-analysis"
MODULES = {
    "pandas": "pandas",
    "numpy": "numpy",
    "scikit-learn": "sklearn",
    "nltk": "nltk",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "jupyter": "jupyter",
    "wordcloud": "wordcloud",
    "joblib": "joblib",
    "pytest": "pytest",
    "ipykernel": "ipykernel",
}


def main():
    if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        raise RuntimeError("Run this script with the project's .venv Python.")
    pins = {}
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            name, pinned = line.split("==", 1)
            pins[name] = pinned
    for name, module in MODULES.items():
        importlib.import_module(module)
        installed = version(name)
        if installed != pins[name]:
            raise RuntimeError(f"{name}: expected {pins[name]}, got {installed}")
        print(f"{name}=={installed}")

    spec = KernelSpecManager().get_kernel_spec(KERNEL_NAME)
    if Path(spec.argv[0]).resolve() != Path(sys.executable).resolve():
        raise RuntimeError("Jupyter kernel does not point to this environment.")
    manager = KernelManager(kernel_name=KERNEL_NAME)
    manager.start_kernel(cwd=str(ROOT))
    client = manager.client()
    client.start_channels()
    try:
        client.wait_for_ready(timeout=60)
        reply = client.execute_interactive(
            "import sys, json; print(json.dumps(sys.executable))",
            timeout=30,
            output_hook=check_kernel_output,
        )
        if reply["content"]["status"] != "ok":
            raise RuntimeError("Kernel execution failed.")
    finally:
        client.stop_channels()
        manager.shutdown_kernel(now=True)
    print("Project environment and Jupyter kernel verified.")


def check_kernel_output(message):
    if message["msg_type"] == "stream":
        executable = json.loads(message["content"]["text"].strip())
        if Path(executable).resolve() != Path(sys.executable).resolve():
            raise RuntimeError("Running kernel uses an unexpected Python.")
        print(f"Kernel Python: {executable}")


if __name__ == "__main__":
    main()

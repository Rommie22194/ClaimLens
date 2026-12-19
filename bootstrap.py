"""One-command setup: python bootstrap.py

Creates .venv, installs requirements.txt into it, and checks one sample post to prove the install
works. The check downloads about 800 MB of models the first time. Safe to run again.
Needs only a Python 3.10+ standard library.
"""

import argparse
import os
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
SAMPLE_POST = "the great barrier reef had mass bleaching from marine heatwaves"


def run(*args: str) -> None:
    subprocess.run([str(PYTHON), *args], cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create .venv, install ClaimLens, and check one sample post.")
    parser.add_argument("--no-check", action="store_true", help="Skip the sample check and its model downloads.")
    args = parser.parse_args()
    if sys.version_info < (3, 10):
        sys.exit(f"ClaimLens needs Python 3.10 or newer, this is {sys.version.split()[0]}.")

    if not PYTHON.exists():
        print(f"Creating {VENV}", flush=True)
        venv.create(VENV, with_pip=True)
    run("-m", "pip", "install", "-r", "requirements.txt")
    if not args.no_check:
        run("-m", "claimlens", "check", SAMPLE_POST)
    print(f"\nReady. Start the demo with:\n  {PYTHON.relative_to(ROOT)} -m streamlit run app.py")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(f"Setup stopped: the command above failed with exit code {error.returncode}.")

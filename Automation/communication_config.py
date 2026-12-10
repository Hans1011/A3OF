"""Shared PC-side signal location. Leave override blank for automatic paths."""
from pathlib import Path

SIGNAL_DIRECTORY = ""  # Optional absolute directory; blank = this Automation folder.
PRE_DETECT_TIMEOUT_SECONDS = 120.0


def signal_path(filename):
    directory = Path(SIGNAL_DIRECTORY).expanduser() if SIGNAL_DIRECTORY else Path(__file__).resolve().parent
    if not directory.is_absolute():
        raise ValueError("SIGNAL_DIRECTORY must be blank or an absolute path")
    if not directory.is_dir():
        raise ValueError("Configured signal directory does not exist")
    return str(directory / filename)

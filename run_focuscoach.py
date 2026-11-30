"""Compatibility launcher for Attune."""

import sys

import run_attune

if __name__ == "__main__":
    sys.exit(run_attune.main())


def __getattr__(name):
    return getattr(run_attune, name)

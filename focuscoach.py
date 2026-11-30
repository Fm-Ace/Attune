"""Compatibility entry point for Attune."""

import sys

import attune

if __name__ == "__main__":
    sys.exit(attune.main())


def __getattr__(name):
    return getattr(attune, name)

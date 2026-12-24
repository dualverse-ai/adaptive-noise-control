#!/usr/bin/env python3
"""Command-line entry point for raw-pixel Atari experiments."""
from anc.atari import parse_args, train


def main(argv=None):
    return train(parse_args(argv))


if __name__ == "__main__":
    main()

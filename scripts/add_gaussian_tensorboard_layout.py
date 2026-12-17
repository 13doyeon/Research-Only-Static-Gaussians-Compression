#!/usr/bin/env python3
"""Add a combined Gaussian-count chart to an existing TensorBoard log."""

import argparse
import os


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Add a multiline chart for existing gaussians/static, "
            "gaussians/dynamic, and gaussians/total scalar tags."
        )
    )
    parser.add_argument("logdir", help="Existing TensorBoard run directory")
    args = parser.parse_args()

    logdir = os.path.abspath(args.logdir)
    if not os.path.isdir(logdir):
        parser.error("log directory does not exist: {}".format(logdir))

    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:
        raise SystemExit(
            "TensorBoard is not installed in this environment. "
            "Install it with `pip install tensorboard` and retry."
        ) from exc

    writer = SummaryWriter(log_dir=logdir)
    writer.add_custom_scalars({
        "Gaussians": {
            "Static, dynamic, and total": [
                "Multiline",
                [
                    "gaussians/static",
                    "gaussians/dynamic",
                    "gaussians/total",
                ],
            ],
        },
    })
    writer.close()
    print("Added the combined Gaussian chart layout to {}".format(logdir))


if __name__ == "__main__":
    main()

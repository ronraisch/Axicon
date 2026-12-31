"""Exercise Studio's coordinator on one trusted, unconfigured checkout."""

import argparse
from pathlib import Path

from axicon.autoship import create, options
from axicon.ship import Shipper


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkout", type=Path)
    cli.add_argument("task", choices=["detection", "segmentation", "dense", "tracking"])
    cli.add_argument("--choice", help="Exact candidate printed by a dry run")
    cli.add_argument("--run", action="store_true")
    args = cli.parse_args()
    checkout = args.checkout.resolve(strict=True)
    root = checkout.parent
    matches = [
        k for k, p in options(root, checkout.name, "cpu").items() if p.task == args.task
    ]
    for k in matches:
        print(k)
    if not args.run:
        return
    if len(matches) == 1 and not args.choice:
        key = matches[0]
    elif args.choice in matches:
        key = args.choice
    else:
        cli.error("Select one listed option")
    profile = create(root, checkout.name, "cpu", key)
    launcher = Shipper(root)
    try:
        for event in launcher.ship(profile):
            print(event["stage"], event["run"], flush=True)
            if event["stage"] == "Ready":
                assert event["report"]["passed"]
                print(event["report"])
                return
        raise RuntimeError("No verified replay")
    finally:
        launcher.stop()


if __name__ == "__main__":
    main()

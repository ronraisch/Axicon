"""Expose short, version-matched documentation without importing a project."""

import json
from importlib.resources import files


def sections():
    intro, *parts = (
        files("axicon").joinpath("GUIDE.md").read_text(encoding="utf8").split("\n## ")
    )
    return {
        "index": intro.strip(),
        **{p.splitlines()[0]: "## " + p.strip() for p in parts},
    }


def show(parser, topic, schema):
    if schema:
        from . import Config, Request
        from .organization import Answers

        model = {"request": Request, "config": Config, "answers": Answers}[schema]
        print(json.dumps(model.model_json_schema(), indent=2))
        return
    pages = sections()
    if topic not in pages:
        parser.error("guide topics: " + ", ".join(pages))
    print(pages[topic])

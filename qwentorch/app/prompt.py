"""`uv run prompt "my text"`: parse arguments, stream a continuation or a reply from a snapshot."""

import argparse
from dataclasses import fields
from pathlib import Path

from rich.console import Console

from qwentorch.api.generation import start_generation
from qwentorch.types.generation_config import GenerationConfigType


def main() -> None:
    parser = argparse.ArgumentParser(description="Prompt a trained snapshot: a pre-trained run continues the text, a post-trained run replies to it.")
    parser.add_argument("text", help="what the model continues or replies to")
    parser.add_argument("--image", type=Path, action="append", default=[], metavar="PATH", help="an image for the model to see before the text; repeat for more")
    parser.add_argument("--run", metavar="NAME", help="a directory name under models/ (default: the latest run)")
    # Every generation setting is a flag, such as --temperature 0.7.
    for field in fields(GenerationConfigType):
        parser.add_argument(f"--{field.name.replace('_', '-')}", type=field.type, default=field.default, metavar="VALUE", help="default: %(default)s")
    settings = vars(parser.parse_args())
    text, image_paths, run_name = settings.pop("text"), settings.pop("image"), settings.pop("run")
    console = Console()
    try:
        config = GenerationConfigType(**settings)
        with console.status("Loading the snapshot"):
            run, pieces = start_generation([*image_paths, text], config, run_name)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))

    console.print(f"[dim]{run.snapshot_paths[-1]}[/dim]")
    # `out` writes text as it is: no markup, no wrapping, so pieces join up into running text. A reply starts its own line.
    console.out(text, end="\n" if run.training_config.stage == "posttrain" else "", style="bold", highlight=False)
    try:
        for piece in pieces:
            console.out(piece, end="", highlight=False)
    except KeyboardInterrupt:
        pass
    console.out()

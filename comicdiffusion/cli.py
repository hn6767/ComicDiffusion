"""Click CLI entry point for ComicDiffusion."""

from __future__ import annotations

import logging
from pathlib import Path

import click

from . import __version__


@click.command()
@click.argument("input_path", type=click.Path(exists=True, path_type=Path))
@click.argument("output_path", type=click.Path(path_type=Path))
@click.option(
    "-p", "--prompt",
    required=True,
    help="Text prompt for image generation (e.g., 'photorealistic, cinematic lighting').",
)
@click.option(
    "-n", "--negative-prompt",
    default="",
    help="Negative prompt to avoid unwanted features.",
)
@click.option(
    "-c", "--config",
    "config_path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Path to custom YAML config file.",
)
@click.option(
    "--reading-order",
    type=click.Choice(["rtl", "ltr"]),
    default=None,
    help="Panel reading order (rtl=manga, ltr=western). Overrides config.",
)
@click.option(
    "--strength",
    type=float,
    default=None,
    help="img2img strength (0=no change, 1=full denoise). Overrides config.",
)
@click.option(
    "--steps",
    type=int,
    default=None,
    help="Number of diffusion steps. Overrides config.",
)
@click.option(
    "--guidance-scale",
    type=float,
    default=None,
    help="Classifier-free guidance scale. Overrides config.",
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["auto", "png", "jpg", "cbz", "pdf"]),
    default=None,
    help="Output format. Overrides config.",
)
@click.option(
    "--save-intermediates",
    is_flag=True,
    default=False,
    help="Save debug images (panels, masks, depth, lineart).",
)
@click.option(
    "-v", "--verbose",
    is_flag=True,
    default=False,
    help="Enable verbose logging.",
)
@click.version_option(version=__version__)
def main(
    input_path: Path,
    output_path: Path,
    prompt: str,
    negative_prompt: str,
    config_path: Path | None,
    reading_order: str | None,
    strength: float | None,
    steps: int | None,
    guidance_scale: float | None,
    output_format: str | None,
    save_intermediates: bool,
    verbose: bool,
) -> None:
    """Convert manga/comic panels to photorealistic images using SDXL.

    INPUT_PATH: Path to input file (image, CBZ, CBR, PDF) or directory.
    OUTPUT_PATH: Path for output file or directory.
    """
    # Set up logging — only show comicdiffusion logs, silence noisy libs
    log_level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    # Silence noisy third-party loggers
    for noisy in [
        "httpcore", "httpx", "urllib3", "requests",
        "diffusers", "transformers", "accelerate",
        "huggingface_hub", "filelock", "safetensors",
    ]:
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # Build config overrides from CLI flags
    overrides: dict = {}
    if reading_order is not None:
        overrides["reading_order"] = reading_order
    if strength is not None:
        overrides.setdefault("diffusion", {})["strength"] = strength
    if steps is not None:
        overrides.setdefault("diffusion", {})["num_inference_steps"] = steps
    if guidance_scale is not None:
        overrides.setdefault("diffusion", {})["guidance_scale"] = guidance_scale
    if output_format is not None:
        overrides.setdefault("output", {})["format"] = output_format
    if save_intermediates:
        overrides.setdefault("output", {})["save_intermediates"] = True

    # Load config
    from .config import load_config

    config = load_config(config_path, overrides)

    # Resolve output path relative to input directory
    if not output_path.is_absolute():
        if input_path.is_dir():
            output_path = input_path / output_path
        else:
            output_path = input_path.parent / output_path

    # Run pipeline
    from .pipeline import Pipeline

    pipeline = Pipeline(config)
    pipeline.process(
        input_path=input_path,
        output_path=output_path,
        prompt=prompt,
        negative_prompt=negative_prompt,
    )

    click.echo(f"Done! Output saved to: {output_path}")


if __name__ == "__main__":
    main()

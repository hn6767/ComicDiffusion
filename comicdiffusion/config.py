"""Configuration management with Pydantic models and YAML loading."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field


class SegmentationConfig(BaseModel):
    min_panel_area_ratio: float = 0.01
    max_panel_area_ratio: float = 0.95
    border_thickness: int = 3
    merge_distance: int = 10


class BubblesConfig(BaseModel):
    min_area: int = 500
    max_area_ratio: float = 0.3
    circularity_threshold: float = 0.3
    kernel_size: int = 5
    inpaint_radius: int = 5


class DiffusionConfig(BaseModel):
    model_id: str = "SG161222/RealVisXL_V5.0"
    # Pass 1: Canny ControlNet — style conversion
    num_inference_steps: int = 40
    strength: float = 0.95
    guidance_scale: float = 7.5
    controlnet_canny_scale: float = 0.5
    controlnet_canny_end: float = 0.4
    # Pass 2: Refinement — polish artifacts
    refine_steps: int = 25
    refine_strength: float = 0.3
    refine_guidance_scale: float = 5.0
    # Upscale panels smaller than this before diffusion (SDXL quality)
    min_dimension: int = 1024
    # VRAM management
    enable_cpu_offload: bool = True
    enable_vae_tiling: bool = True
    dtype: str = "float16"


class CharactersConfig(BaseModel):
    face_detection_threshold: float = 0.5
    similarity_threshold: float = 0.6
    model_name: str = "antelopev2"


class OutputConfig(BaseModel):
    format: str = "auto"
    jpeg_quality: int = 95
    save_intermediates: bool = False


class ComicDiffusionConfig(BaseModel):
    reading_order: str = "rtl"
    segmentation: SegmentationConfig = Field(default_factory=SegmentationConfig)
    bubbles: BubblesConfig = Field(default_factory=BubblesConfig)
    diffusion: DiffusionConfig = Field(default_factory=DiffusionConfig)
    characters: CharactersConfig = Field(default_factory=CharactersConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)


def load_config(
    config_path: Optional[Path] = None,
    overrides: Optional[dict] = None,
) -> ComicDiffusionConfig:
    """Load config from YAML file with optional overrides."""
    data = {}

    # Load default config
    default_path = Path(__file__).parent.parent / "config" / "default.yaml"
    if default_path.exists():
        with open(default_path) as f:
            data = yaml.safe_load(f) or {}

    # Load user config on top
    if config_path and config_path.exists():
        with open(config_path) as f:
            user_data = yaml.safe_load(f) or {}
        _deep_merge(data, user_data)

    # Apply CLI overrides
    if overrides:
        _deep_merge(data, overrides)

    return ComicDiffusionConfig(**data)


def _deep_merge(base: dict, override: dict) -> None:
    """Recursively merge override into base dict in-place."""
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value

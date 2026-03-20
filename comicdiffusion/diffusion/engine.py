"""Photorealistic diffusion engine using RealVisXL + ControlNet Canny (two-pass)."""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image

from ..config import DiffusionConfig
from ..models import PanelData
from .vram import clear_vram, get_torch_dtype, log_vram

logger = logging.getLogger(__name__)


def _suppress_progress_bars():
    """Context-manager-like setup to suppress diffusers/tqdm progress bars."""
    import diffusers.utils.logging as diff_logging
    import tqdm as _tqdm_mod

    diff_logging.disable_progress_bar()
    orig_tqdm = _tqdm_mod.tqdm
    _tqdm_mod.tqdm = lambda *a, **kw: orig_tqdm(*a, **{**kw, "disable": True})
    return diff_logging, _tqdm_mod, orig_tqdm


def _restore_progress_bars(diff_logging, _tqdm_mod, orig_tqdm):
    """Restore progress bars after generation."""
    _tqdm_mod.tqdm = orig_tqdm
    diff_logging.enable_progress_bar()


class DiffusionEngine:
    """Two-pass photorealistic SDXL pipeline.

    Pass 1: ControlNet Canny guides composition while high img2img strength
            converts anime style to photorealistic.
    Pass 2: Low-strength img2img refinement cleans up artifacts.
    """

    def __init__(self, config: DiffusionConfig):
        self.config = config
        self.canny_pipe = None
        self.refine_pipe = None
        self.dtype = get_torch_dtype(config.dtype)

    def load(self) -> None:
        """Load both pipelines: Canny ControlNet + refinement img2img."""
        from diffusers import (
            ControlNetModel,
            DPMSolverMultistepScheduler,
            StableDiffusionXLControlNetImg2ImgPipeline,
            StableDiffusionXLImg2ImgPipeline,
        )

        log_vram("before load")

        # --- Pass 1 pipeline: ControlNet Canny ---
        logger.info("Loading ControlNet Canny SDXL...")
        controlnet = ControlNetModel.from_pretrained(
            "diffusers/controlnet-canny-sdxl-1.0",
            torch_dtype=self.dtype,
            variant="fp16",
            use_safetensors=True,
        )

        logger.info("Loading RealVisXL V5 (Canny pipeline)...")
        self.canny_pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
            self.config.model_id,
            controlnet=controlnet,
            torch_dtype=self.dtype,
            variant="fp16",
            use_safetensors=True,
        )

        self.canny_pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.canny_pipe.scheduler.config,
            algorithm_type="sde-dpmsolver++",
            use_karras_sigmas=True,
        )

        if self.config.enable_cpu_offload:
            self.canny_pipe.enable_model_cpu_offload()
        else:
            self.canny_pipe = self.canny_pipe.to("cuda")

        if self.config.enable_vae_tiling:
            self.canny_pipe.vae.enable_tiling()

        log_vram("after canny pipe load")

        # --- Pass 2 pipeline: pure img2img refinement ---
        # Shares components with the canny pipeline to save VRAM
        logger.info("Loading RealVisXL V5 (refinement pipeline)...")
        self.refine_pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
            self.config.model_id,
            torch_dtype=self.dtype,
            variant="fp16",
            use_safetensors=True,
        )

        self.refine_pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.refine_pipe.scheduler.config,
            algorithm_type="sde-dpmsolver++",
            use_karras_sigmas=True,
        )

        if self.config.enable_cpu_offload:
            self.refine_pipe.enable_model_cpu_offload()
        else:
            self.refine_pipe = self.refine_pipe.to("cuda")

        if self.config.enable_vae_tiling:
            self.refine_pipe.vae.enable_tiling()

        log_vram("after refine pipe load")

    def _make_canny(self, pil_image: Image.Image) -> Image.Image:
        """Extract Canny edges from PIL image."""
        img_np = np.array(pil_image)
        if len(img_np.shape) == 3:
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_np
        edges = cv2.Canny(gray, 50, 150)
        edges_rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
        return Image.fromarray(edges_rgb)

    def generate(
        self,
        panel: PanelData,
        prompt: str,
        negative_prompt: str = "",
    ) -> np.ndarray:
        """Generate a photorealistic version of a panel using two-pass approach.

        Pass 1: Canny ControlNet + high strength converts style while
                preserving composition via edge structure.
        Pass 2: Low-strength refinement polishes the result.

        Args:
            panel: Panel data with original image.
            prompt: Text prompt for generation.
            negative_prompt: Negative prompt.

        Returns:
            Generated image in BGR format (numpy array).
        """
        if self.canny_pipe is None or self.refine_pipe is None:
            raise RuntimeError("Pipeline not loaded. Call load() first.")

        # Prepare source image (use bubble-removed version if available)
        source = panel.image_no_bubbles if panel.image_no_bubbles is not None else panel.image
        source_rgb = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
        source_pil = Image.fromarray(source_rgb)

        # Upscale small panels — SDXL produces much better results at 1024px+
        w, h = source_pil.size
        min_dim = self.config.min_dimension
        if min(w, h) < min_dim:
            scale = min_dim / min(w, h)
            w = (int(w * scale) // 8) * 8
            h = (int(h * scale) // 8) * 8
        else:
            w = (w // 8) * 8
            h = (h // 8) * 8
        source_pil = source_pil.resize((w, h), Image.LANCZOS)

        # Extract Canny edges — style-agnostic structural guide
        canny_pil = self._make_canny(source_pil)

        neg = negative_prompt or (
            "(anime:1.5), (cartoon:1.5), (manga:1.5), (comic:1.4), (illustration:1.4), "
            "(painting:1.4), (3d render:1.3), (CGI:1.3), (doll:1.2), (plastic:1.2), "
            "(worst quality:2), (low quality:2), drawing, sketch, flat colors, lineart, "
            "(cel shading:1.3), (flat shading:1.3), (digital art:1.3), (figurine:1.3), "
            "blurry, deformed, ugly, extra fingers, text, watermark"
        )

        diff_logging, _tqdm_mod, orig_tqdm = _suppress_progress_bars()
        try:
            # --- Pass 1: Canny-guided style conversion ---
            pass1_result = self.canny_pipe(
                prompt=prompt,
                negative_prompt=neg,
                image=source_pil,
                control_image=canny_pil,
                num_inference_steps=self.config.num_inference_steps,
                strength=self.config.strength,
                guidance_scale=self.config.guidance_scale,
                controlnet_conditioning_scale=self.config.controlnet_canny_scale,
                control_guidance_start=0.0,
                control_guidance_end=self.config.controlnet_canny_end,
                generator=torch.Generator(device="cpu").manual_seed(42),
            ).images[0]

            # --- Pass 2: Refinement ---
            final_result = self.refine_pipe(
                prompt=prompt,
                negative_prompt=neg,
                image=pass1_result,
                num_inference_steps=self.config.refine_steps,
                strength=self.config.refine_strength,
                guidance_scale=self.config.refine_guidance_scale,
                generator=torch.Generator(device="cpu").manual_seed(42),
            ).images[0]
        finally:
            _restore_progress_bars(diff_logging, _tqdm_mod, orig_tqdm)

        # Convert back to BGR numpy
        result_np = np.array(final_result)
        result_bgr = cv2.cvtColor(result_np, cv2.COLOR_RGB2BGR)

        # Resize back to original panel dimensions if needed
        orig_h, orig_w = source.shape[:2]
        if result_bgr.shape[:2] != (orig_h, orig_w):
            result_bgr = cv2.resize(result_bgr, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)

        return result_bgr

    def unload(self) -> None:
        """Unload both pipelines to free GPU memory."""
        if self.canny_pipe is not None:
            del self.canny_pipe
            self.canny_pipe = None
        if self.refine_pipe is not None:
            del self.refine_pipe
            self.refine_pipe = None
        clear_vram()
        log_vram("after unload")

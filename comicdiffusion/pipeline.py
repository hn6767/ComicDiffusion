"""Pipeline orchestrator."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import cv2
from tqdm import tqdm

from .config import ComicDiffusionConfig, load_config
from .models import PageData, PanelData

logger = logging.getLogger(__name__)


def _find_completed_pages(output_path: Path) -> set[str]:
    """Check which pages already have output files (for resume support)."""
    completed = set()
    if not output_path.exists():
        return completed

    if output_path.is_dir():
        for f in output_path.iterdir():
            if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                completed.add(f.stem)
    return completed


class Pipeline:
    """Main orchestrator for the comic diffusion pipeline."""

    def __init__(self, config: Optional[ComicDiffusionConfig] = None):
        if config is None:
            config = load_config()
        self.config = config

    def process(
        self,
        input_path: Path,
        output_path: Path,
        prompt: str,
        negative_prompt: str = "",
    ) -> None:
        """Run the full pipeline on an input file.

        Pipeline stages:
        1. Read input pages
        2. Segment panels
        3. Detect text regions & inpaint them out
        4. Diffuse panels (RealVisXL + ControlNet Tile Realistic)
        5. Re-overlay text regions
        6. Assemble pages & write output (incrementally)
        """
        from .io.reader import read_input
        from .segmentation.panels import segment_panels
        from .bubbles.detector import detect_bubbles
        from .bubbles.remover import remove_bubbles
        from .diffusion.engine import DiffusionEngine
        from .postprocessing.overlay import overlay_bubbles
        from .postprocessing.assembler import assemble_page

        # --- Phase 1: Read input ---
        raw_pages = read_input(input_path)
        all_page_data: list[PageData] = []
        for name, img in raw_pages:
            all_page_data.append(PageData(name=name, image=img))
        logger.info(f"Loaded {len(all_page_data)} pages")

        # --- Resume: skip pages that already have output ---
        completed = _find_completed_pages(output_path)
        if completed:
            logger.info(f"Found {len(completed)} already-completed pages, resuming...")

        pages = [p for p in all_page_data if p.name not in completed]
        skipped = len(all_page_data) - len(pages)

        if not pages:
            logger.info("All pages already processed. Nothing to do.")
            return

        if skipped:
            logger.info(f"Skipping {skipped} completed pages, processing {len(pages)} remaining")

        # --- Phase 2: Panel segmentation (CPU) ---
        for page in pages:
            page.panels = segment_panels(
                page.image, self.config.segmentation, self.config.reading_order
            )
        all_panels = [p for page in pages for p in page.panels]
        total_panels = len(all_panels)
        logger.info(f"Found {total_panels} panels across {len(pages)} pages")

        # Steps: text_detect + diffuse + overlay per panel, + assemble per page
        total_steps = total_panels * 3 + len(pages)

        bar = tqdm(total=total_steps, desc="Processing", unit="step",
                   bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]")

        # --- Phase 3: Text detection & removal (CPU) ---
        bar.set_description("Detecting text")
        for panel in all_panels:
            panel.bubbles = detect_bubbles(panel.image, self.config.bubbles)
            panel.image_no_bubbles = remove_bubbles(
                panel.image, panel.bubbles, self.config.bubbles
            )
            bar.update(1)

        # --- Phase 4: Diffusion (GPU) ---
        bar.set_description("Loading models")
        engine = DiffusionEngine(self.config.diffusion)
        engine.load()

        output_path.mkdir(parents=True, exist_ok=True)

        for page in pages:
            # Diffuse all panels in this page
            for panel in page.panels:
                bar.set_description(f"Diffusing {page.name} panel {panel.index}")
                panel.diffused = engine.generate(
                    panel=panel,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                )
                bar.update(1)

            # Overlay text and assemble immediately
            bar.set_description(f"Finishing {page.name}")
            for panel in page.panels:
                panel.final = overlay_bubbles(panel)
                bar.update(1)

            page.result = assemble_page(page)
            bar.update(1)

            # Write this page right away so progress is saved
            filepath = output_path / f"{page.name}.png"
            cv2.imwrite(str(filepath), page.result)
            logger.info(f"Saved {filepath.name}")

            # Save intermediates for this page if configured
            if self.config.output.save_intermediates:
                self._save_page_intermediates(page, output_path)

        engine.unload()
        bar.close()

        logger.info(f"All done! {len(pages)} pages saved to {output_path}")

    def _save_page_intermediates(
        self, page: PageData, output_path: Path
    ) -> None:
        """Save debug images for a single page."""
        debug_dir = output_path / "debug" if not output_path.suffix else output_path.parent / "debug"
        debug_dir.mkdir(parents=True, exist_ok=True)

        for panel in page.panels:
            prefix = f"{page.name}_panel{panel.index}"
            cv2.imwrite(
                str(debug_dir / f"{prefix}_original.png"), panel.image
            )
            if panel.image_no_bubbles is not None:
                cv2.imwrite(
                    str(debug_dir / f"{prefix}_no_bubbles.png"),
                    panel.image_no_bubbles,
                )
            if panel.diffused is not None:
                cv2.imwrite(
                    str(debug_dir / f"{prefix}_diffused.png"),
                    panel.diffused,
                )
            for i, bubble in enumerate(panel.bubbles):
                cv2.imwrite(
                    str(debug_dir / f"{prefix}_text_mask_{i}.png"),
                    bubble.mask * 255,
                )

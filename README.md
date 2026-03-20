# ComicDiffusion

Manga-to-photorealistic image pipeline using Stable Diffusion XL. Converts manga/comic pages into photorealistic renders while preserving panel composition, layout, and text.

## How It Works

1. **Panel Segmentation** — Detects and extracts individual panels using YOLOv5
2. **Text Bubble Detection** — Identifies and removes speech bubbles/text
3. **Diffusion** — Converts anime art to photorealistic style via two-pass Canny ControlNet + img2img refinement (RealVisXL V5)
4. **Reassembly** — Composites converted panels back into the original page layout with text overlaid

## Requirements

- Python 3.10+
- NVIDIA GPU with 12GB+ VRAM (tested on RTX 5070)
- PyTorch with CUDA support

### External Dependencies

Clone these repos into the project root:

```bash
git clone https://github.com/dmMaze/comic-text-detector.git
git clone https://github.com/avans06/AdenzuMangaPanelExtractor.git Manga-Panel-Extractor
```

## Setup

```bash
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -e .
```

## Usage

```bash
# Run the pipeline on a manga volume
python run_pipeline.py --input <path-to-manga> --output <output-dir>

# Or use the CLI
comicdiffusion --help
```

## Project Structure

```
comicdiffusion/
├── segmentation/   # Panel detection (YOLOv5)
├── bubbles/        # Text bubble detection & removal
├── preprocessing/  # Edge detection, depth maps
├── diffusion/      # SDXL img2img + ControlNet engine
├── characters/     # Character detection & embeddings
├── postprocessing/ # Panel reassembly & text overlay
├── io/             # File reading/writing (PDF, CBZ, images)
└── config.py       # Pipeline configuration
```

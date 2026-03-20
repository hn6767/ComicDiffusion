"""Full pipeline: manga pages -> photorealistic pages with bubbles re-overlaid.

Uses:
  - YOLOv5 (Manga-Panel-Extractor) for panel detection
  - YOLOv8m (ogkalu) for speech bubble detection
  - comic-text-detector for text mask generation
  - RealVisXL V5 + ControlNet Lineart for diffusion
  - OpenCV TELEA for inpainting text out before diffusion
  - Bubble region cut-and-paste for re-overlay after diffusion

Output: Only final reassembled pages in the output directory.
"""

import sys
import gc
import cv2
import numpy as np
import torch
import pathlib
import warnings
from PIL import Image
from pathlib import Path
from collections import defaultdict

# ─── Config ──────────────────────────────────────────────────
DATA_DIR = Path("data/SD")
OUTPUT_DIR = Path("current_test_output")
DTYPE = torch.float16

SDXL_RESOLUTIONS = [
    (1024, 1024), (1152, 896), (896, 1152), (1216, 832),
    (832, 1216), (1344, 768), (768, 1344), (1536, 640), (640, 1536),
]

NEGATIVE_PROMPT = (
    "(anime:1.5), (cartoon:1.5), (manga:1.5), (illustration:1.4), "
    "(painting:1.3), (3d render:1.3), (doll:1.2), (plastic skin:1.3), "
    "(worst quality:2), (low quality:2), drawing, sketch, lineart, "
    "(cel shading:1.3), (digital art:1.3), oversaturated, HDR"
)
QUALITY_PROMPT_2 = (
    "candid photograph, shot on Fujifilm X-T5 85mm f/1.4, Kodak Portra 400 film, "
    "natural skin texture with pores and imperfections, unretouched, natural lighting, "
    "film grain, shallow depth of field, real person"
)
NEGATIVE_PROMPT_2 = (
    "airbrushed, over-processed, smooth skin, porcelain skin, "
    "stock photo, symmetrical face, perfect skin, CGI, plastic"
)

EXCLUDE_TAGS = {
    "monochrome", "greyscale", "comic", "speech_bubble", "screentones",
    "english_text", "signature", "simple_background", "white_background",
    "manga", "lineart", "spot_color", "thought_bubble", "|_|",
    "1girl", "2girls", "3girls", "4girls", "5girls", "6+girls",
    "1boy", "2boys", "3boys", "4boys", "5boys", "6+boys",
    "multiple_girls", "multiple_boys", "solo", "solo_focus", "male_focus",
}

APPEARANCE_TAGS = {
    "long_hair", "short_hair", "medium_hair", "very_long_hair",
    "black_hair", "brown_hair", "blonde_hair", "red_hair", "white_hair",
    "blue_hair", "pink_hair", "grey_hair",
    "straight_hair", "wavy_hair", "curly_hair", "ponytail", "twintails",
    "braid", "bun", "bob_cut",
    "bangs", "blunt_bangs", "side_bangs", "swept_bangs", "hair_over_one_eye",
    "glasses", "earrings", "jewelry", "necklace", "bracelet",
    "mole", "mole_under_eye", "freckles", "scar",
    "collared_shirt", "shirt", "jacket", "blazer", "necktie", "bowtie",
    "school_uniform", "skirt", "pants", "dress", "hoodie", "sweater",
    "facial_hair", "beard", "mustache",
}

SCENE_TAGS = {
    "indoors", "outdoors", "classroom", "train_interior", "bus_interior",
    "kitchen", "bedroom", "hallway", "street", "park", "school",
    "table", "desk", "school_desk", "chair", "window",
    "food", "chopsticks", "cup", "book", "phone",
    "sitting", "standing", "walking", "running",
    "eating", "drinking", "reading", "holding",
}

EXPRESSION_TAGS = {
    "smile", "grin", "angry", "sad", "crying", "laughing",
    "surprised", "shocked", "worried", "confused", "embarrassed",
    "closed_eyes", "half-closed_eyes", "open_mouth", "closed_mouth",
    "blush", "sweatdrop", "anger_vein", "shaded_face",
    "looking_at_viewer", "looking_away", "looking_down", "looking_up",
    "parted_lips", "frown", "pout", "tears",
    "from_side", "from_behind", "profile",
    "upper_body", "cowboy_shot", "close-up", "portrait",
}


def snap_to_sdxl_resolution(width, height):
    aspect = width / height
    best, best_diff = None, float("inf")
    for w, h in SDXL_RESOLUTIONS:
        diff = abs(w / h - aspect)
        if diff < best_diff:
            best_diff, best = diff, (w, h)
    return best


# ═════════════════════════════════════════════════════════════
# PHASE 1: Detection (panels, bubbles, text)
# ═════════════════════════════════════════════════════════════

def load_panel_model():
    model_path = Path("Manga-Panel-Extractor/src/ai-models/2024-11-00/best.pt")
    temp = pathlib.PosixPath
    pathlib.PosixPath = pathlib.WindowsPath
    model = torch.hub.load('ultralytics/yolov5', 'custom', path=str(model_path), trust_repo=True)
    pathlib.PosixPath = temp
    return model


def load_bubble_model():
    from ultralytics import YOLO
    from huggingface_hub import hf_hub_download
    path = hf_hub_download('ogkalu/comic-speech-bubble-detector-yolov8m',
                           'comic-speech-bubble-detector.pt')
    return YOLO(path)


def load_text_detector():
    ctd_dir = Path("comic-text-detector").resolve()
    sys.path.insert(0, str(ctd_dir))
    from inference import TextDetector
    model_path = str(ctd_dir / "data" / "comictextdetector.pt")
    return TextDetector(model_path=model_path, input_size=1024, device='cuda', act='leaky')


def detect_panels(model, page_bgr, conf=0.9):
    gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
    processed = cv2.Laplacian(cv2.GaussianBlur(gray, (3, 3), 0), -1)
    warnings.filterwarnings("ignore", category=FutureWarning)
    results = model(processed)
    warnings.filterwarnings("default", category=FutureWarning)
    bboxes = []
    for det in results.xyxy[0]:
        x1, y1, x2, y2, c, cls = det.tolist()
        if c < conf:
            continue
        bboxes.append(tuple(map(int, [x1, y1, x2, y2])))
    bboxes.sort(key=lambda b: (b[1], -b[0]))
    return bboxes


def detect_bubbles(model, image, conf=0.5):
    results = model.predict(source=image, conf=conf, verbose=False)
    return results[0].boxes.xyxy.cpu().numpy().astype(int)


def detect_text_mask(detector, image):
    mask, mask_refined, blk_list = detector(image)
    return mask_refined


# ═════════════════════════════════════════════════════════════
# PHASE 2: Clean panels (remove bubbles + text via inpainting)
# ═════════════════════════════════════════════════════════════

def build_removal_mask(panel_h, panel_w, panel_bbox, bubble_boxes_abs, text_mask_full):
    """Build inpainting mask for a panel from bubble boxes + text mask."""
    px1, py1, px2, py2 = panel_bbox
    mask = np.zeros((panel_h, panel_w), dtype=np.uint8)

    for bx1, by1, bx2, by2 in bubble_boxes_abs:
        lx1 = max(0, bx1 - px1)
        ly1 = max(0, by1 - py1)
        lx2 = min(panel_w, bx2 - px1)
        ly2 = min(panel_h, by2 - py1)
        if lx1 < lx2 and ly1 < ly2:
            mask[ly1:ly2, lx1:lx2] = 255

    text_crop = text_mask_full[py1:py2, px1:px2]
    if text_crop.shape[:2] == (panel_h, panel_w):
        mask = cv2.bitwise_or(mask, text_crop)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.dilate(mask, kernel, iterations=2)
    return mask


def inpaint_panel(panel_bgr, mask):
    return cv2.inpaint(panel_bgr, mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)


# ═════════════════════════════════════════════════════════════
# PHASE 3: Character Analysis (faces + tags + prompts)
# ═════════════════════════════════════════════════════════════

def detect_faces_in_panel(panel_bgr):
    from imgutils.detect import detect_faces
    panel_rgb = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(panel_rgb)
    h, w = panel_bgr.shape[:2]
    try:
        faces = detect_faces(pil)
    except Exception:
        return []
    crops = []
    for bbox, label, score in faces:
        if score < 0.5:
            continue
        x1, y1, x2, y2 = [int(c) for c in bbox]
        pad_w, pad_h = int((x2-x1)*0.3), int((y2-y1)*0.3)
        x1, y1 = max(0, x1-pad_w), max(0, y1-pad_h)
        x2, y2 = min(w, x2+pad_w), min(h, y2+pad_h)
        crops.append(((x1,y1,x2,y2), pil.crop((x1,y1,x2,y2)), score))
    return crops


def cluster_faces(all_face_data):
    from imgutils.metrics import ccip_batch_differences
    if not all_face_data:
        return {}, [], None
    crops = [d[3] for d in all_face_data]
    diffs = ccip_batch_differences(crops)
    n = len(crops)
    THRESHOLD = 0.12
    labels = [-1] * n
    next_label = 0
    for i in range(n):
        if labels[i] >= 0:
            continue
        labels[i] = next_label
        queue = [i]
        while queue:
            curr = queue.pop(0)
            for j in range(n):
                if labels[j] >= 0:
                    continue
                if diffs[curr][j] < THRESHOLD:
                    labels[j] = next_label
                    queue.append(j)
        next_label += 1
    clusters = defaultdict(list)
    for idx, label in enumerate(labels):
        pi, panel_idx, fi, _ = all_face_data[idx]
        clusters[label].append((pi, panel_idx, fi))
    return dict(clusters), labels, diffs


def tag_image(pil_image):
    from imgutils.tagging import get_wd14_tags
    rating, general, character = get_wd14_tags(pil_image)
    return {t: c for t, c in general.items() if c >= 0.35 and t not in EXCLUDE_TAGS}


def build_character_profiles(clusters, all_face_data, face_tags):
    profiles = {}
    for cluster_id, members in clusters.items():
        tag_counts = defaultdict(list)
        for pi, panel_idx, fi in members:
            key = (pi, panel_idx, fi)
            if key not in face_tags:
                continue
            for tag, conf in face_tags[key].items():
                tag_counts[tag].append(conf)

        min_app = max(1, len(members) * 0.4)
        stable = {}
        for tag, confs in tag_counts.items():
            if tag in APPEARANCE_TAGS and len(confs) >= min_app:
                stable[tag] = sum(confs) / len(confs)

        # Gender detection from face crops
        from imgutils.tagging import get_wd14_tags
        female_votes, male_votes = 0, 0
        for pi, panel_idx, fi in members[:3]:
            for d in all_face_data:
                if d[0] == pi and d[1] == panel_idx and d[2] == fi:
                    try:
                        _, gen, _ = get_wd14_tags(d[3])
                        if gen.get("1girl", 0) > gen.get("1boy", 0):
                            female_votes += 1
                        else:
                            male_votes += 1
                    except Exception:
                        pass
                    break

        gender = "female" if female_votes >= male_votes else "male"
        profiles[cluster_id] = {
            "appearance": dict(sorted(stable.items(), key=lambda x: -x[1])),
            "count": len(members),
            "gender": gender,
        }
    return profiles


def generate_prompt(panel_tags, face_crops_in_panel, character_profiles, cluster_assignments):
    char_desc = ""
    if face_crops_in_panel:
        primary = face_crops_in_panel[0]
        cluster_id = cluster_assignments.get(primary["key"])
        if cluster_id is not None and cluster_id in character_profiles:
            profile = character_profiles[cluster_id]
            gender = "girl" if profile["gender"] == "female" else "boy"
            appearance = profile["appearance"]
            hair = [t.replace("_"," ") for t in appearance if "hair" in t or "bangs" in t]
            clothing = [t.replace("_"," ") for t in appearance
                       if t in {"school_uniform","jacket","blazer","shirt","collared_shirt",
                                "necktie","skirt","pants","dress"}]
            features = [t.replace("_"," ") for t in appearance
                       if t in {"mole_under_eye","mole","glasses","earrings","freckles","scar"}]
            parts = [f"Japanese teenage {gender}"]
            if hair: parts.append(f"with {', '.join(hair[:2])}")
            if features: parts.append(f"with {', '.join(features[:2])}")
            if clothing: parts.append(f"wearing {', '.join(clothing[:3])}")
            char_desc = " ".join(parts)

    if not char_desc:
        char_desc = "Japanese teenager"

    scene_parts, expr_parts = [], []
    for tag, conf in sorted(panel_tags.items(), key=lambda x: -x[1]):
        clean = tag.replace("_", " ")
        if tag in SCENE_TAGS and len(scene_parts) < 4:
            scene_parts.append(clean)
        elif tag in EXPRESSION_TAGS and len(expr_parts) < 3:
            expr_parts.append(clean)

    parts = [char_desc]
    if expr_parts: parts.append(", ".join(expr_parts))
    if scene_parts: parts.append(", ".join(scene_parts))
    prompt = ", ".join(parts)
    words = prompt.split()
    if len(words) > 50:
        prompt = " ".join(words[:50])
    return prompt


# ═════════════════════════════════════════════════════════════
# PHASE 4: Diffusion
# ═════════════════════════════════════════════════════════════

def load_diffusion_pipelines():
    from diffusers import (
        ControlNetModel, StableDiffusionXLControlNetPipeline,
        StableDiffusionXLImg2ImgPipeline, DPMSolverMultistepScheduler,
    )
    print("  Loading ControlNet Lineart SDXL...")
    controlnet = ControlNetModel.from_pretrained(
        "ShermanG/ControlNet-Standard-Lineart-for-SDXL",
        torch_dtype=DTYPE, use_safetensors=True,
    )
    print("  Loading RealVisXL V5.0 + ControlNet...")
    cn_pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        "SG161222/RealVisXL_V5.0",
        controlnet=controlnet,
        torch_dtype=DTYPE, variant="fp16", use_safetensors=True,
    )
    cn_pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        cn_pipe.scheduler.config, algorithm_type="sde-dpmsolver++", use_karras_sigmas=True,
    )
    cn_pipe.enable_model_cpu_offload()
    cn_pipe.vae.enable_tiling()

    print("  Loading refinement pipeline...")
    refine_pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        "SG161222/RealVisXL_V5.0",
        torch_dtype=DTYPE, variant="fp16", use_safetensors=True,
    )
    refine_pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        refine_pipe.scheduler.config, algorithm_type="sde-dpmsolver++", use_karras_sigmas=True,
    )
    refine_pipe.enable_model_cpu_offload()
    refine_pipe.vae.enable_tiling()
    return cn_pipe, refine_pipe


def extract_lineart(pil_image):
    from controlnet_aux import LineartAnimeDetector
    detector = LineartAnimeDetector.from_pretrained("lllyasviel/Annotators")
    w, h = pil_image.size
    return detector(pil_image, detect_resolution=min(w, h), image_resolution=min(w, h))


def diffuse_panel(panel_bgr, prompt, cn_pipe, refine_pipe):
    orig_h, orig_w = panel_bgr.shape[:2]
    sdxl_w, sdxl_h = snap_to_sdxl_resolution(orig_w, orig_h)

    source_rgb = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2RGB)
    source_pil = Image.fromarray(source_rgb).resize((sdxl_w, sdxl_h), Image.LANCZOS)

    lineart_pil = extract_lineart(source_pil)
    lineart_np = np.array(lineart_pil)
    if len(lineart_np.shape) == 2:
        lineart_np = cv2.cvtColor(lineart_np, cv2.COLOR_GRAY2RGB)
    lineart_control = Image.fromarray(lineart_np)

    # Pass 1: ControlNet lineart
    result = cn_pipe(
        prompt=prompt, prompt_2=QUALITY_PROMPT_2,
        negative_prompt=NEGATIVE_PROMPT, negative_prompt_2=NEGATIVE_PROMPT_2,
        image=lineart_control, width=sdxl_w, height=sdxl_h,
        num_inference_steps=30, guidance_scale=6.0,
        controlnet_conditioning_scale=0.4,
        generator=torch.Generator(device="cpu").manual_seed(42),
    ).images[0]

    # Pass 2: refinement
    result = refine_pipe(
        prompt=prompt, prompt_2=QUALITY_PROMPT_2,
        negative_prompt=NEGATIVE_PROMPT, negative_prompt_2=NEGATIVE_PROMPT_2,
        image=result, num_inference_steps=20, strength=0.25, guidance_scale=5.0,
        generator=torch.Generator(device="cpu").manual_seed(42),
    ).images[0]

    result_bgr = cv2.cvtColor(np.array(result), cv2.COLOR_RGB2BGR)
    return cv2.resize(result_bgr, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)


# ═════════════════════════════════════════════════════════════
# PHASE 5: Bubble overlay + page assembly
# ═════════════════════════════════════════════════════════════

def overlay_bubbles_on_diffused(diffused_panel, original_panel, bubble_boxes_abs, panel_bbox):
    """Paste original bubble regions back onto diffused panel."""
    px1, py1, px2, py2 = panel_bbox
    ph, pw = diffused_panel.shape[:2]
    result = diffused_panel.copy()

    for bx1, by1, bx2, by2 in bubble_boxes_abs:
        # Convert to panel-local coords
        lx1 = max(0, bx1 - px1)
        ly1 = max(0, by1 - py1)
        lx2 = min(pw, bx2 - px1)
        ly2 = min(ph, by2 - py1)
        if lx1 >= lx2 or ly1 >= ly2:
            continue

        # Extract bubble region from original
        orig_region = original_panel[ly1:ly2, lx1:lx2]

        # Create a soft-edge mask for blending (feathered edges)
        h_r, w_r = orig_region.shape[:2]
        mask = np.ones((h_r, w_r), dtype=np.float32)
        feather = min(8, min(h_r, w_r) // 4)
        if feather > 1:
            for f in range(feather):
                alpha = (f + 1) / feather
                mask[f, :] *= alpha
                mask[-(f+1), :] *= alpha
                mask[:, f] *= alpha
                mask[:, -(f+1)] *= alpha
        mask_3ch = np.stack([mask]*3, axis=-1)

        # Blend
        result[ly1:ly2, lx1:lx2] = (
            orig_region.astype(np.float32) * mask_3ch +
            result[ly1:ly2, lx1:lx2].astype(np.float32) * (1.0 - mask_3ch)
        ).astype(np.uint8)

    return result


def assemble_page(original_page, panel_bboxes, final_panels):
    """Place final panels back into page layout."""
    result = original_page.copy()
    for (x1, y1, x2, y2), panel in zip(panel_bboxes, final_panels):
        ph, pw = y2 - y1, x2 - x1
        if panel.shape[:2] != (ph, pw):
            panel = cv2.resize(panel, (pw, ph), interpolation=cv2.INTER_LANCZOS4)
        result[y1:y2, x1:x2] = panel
    return result


# ═════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    OUTPUT_DIR.mkdir(exist_ok=True)

    IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    pages = []
    for p in sorted(DATA_DIR.iterdir()):
        if p.suffix.lower() in IMAGE_EXTS:
            img = cv2.imread(str(p))
            if img is not None:
                pages.append((p.stem, img))
                print(f"Loaded: {p.name} ({img.shape[1]}x{img.shape[0]})")

    if not pages:
        print(f"No images found in {DATA_DIR}")
        sys.exit(1)

    # ─── PHASE 1: Load detection models + detect everything ───
    print("\n" + "=" * 60)
    print("PHASE 1: Panel + Bubble + Text Detection")
    print("=" * 60)

    # Load panel model first (uses torch.hub)
    print("  Loading panel detector (YOLOv5)...")
    panel_model = load_panel_model()
    print("  Loading bubble detector (YOLOv8m)...")
    bubble_model = load_bubble_model()

    # Clean torch.hub pollution before loading comic-text-detector
    hub_paths = [p for p in sys.path if 'ultralytics_yolov5' in p]
    for p in hub_paths:
        sys.path.remove(p)
    for k in list(sys.modules):
        if k in ('utils', 'models') or k.startswith('utils.') or k.startswith('models.'):
            del sys.modules[k]

    print("  Loading text detector (comic-text-detector)...")
    text_detector = load_text_detector()

    # Detect everything per page
    page_data = []  # list of dicts per page
    for name, img in pages:
        print(f"\n  {name}:")
        panel_bboxes = detect_panels(panel_model, img)
        bubble_boxes = detect_bubbles(bubble_model, img)
        text_mask = detect_text_mask(text_detector, img)
        print(f"    {len(panel_bboxes)} panels, {len(bubble_boxes)} bubbles")

        # Build clean panels
        clean_panels = []
        original_panels = []
        for x1, y1, x2, y2 in panel_bboxes:
            panel = img[y1:y2, x1:x2].copy()
            original_panels.append(panel)
            ph, pw = panel.shape[:2]
            mask = build_removal_mask(ph, pw, (x1, y1, x2, y2), bubble_boxes, text_mask)
            clean = inpaint_panel(panel, mask)
            clean_panels.append(clean)

        page_data.append({
            "name": name,
            "image": img,
            "panel_bboxes": panel_bboxes,
            "bubble_boxes": bubble_boxes,
            "original_panels": original_panels,
            "clean_panels": clean_panels,
        })

    # Free detection models and clean up sys.path/modules pollution
    del panel_model, bubble_model, text_detector
    gc.collect()
    torch.cuda.empty_cache()

    # Remove comic-text-detector path and its cached modules to prevent
    # conflicts with diffusers (bitsandbytes inspect issue with 'utils' namespace)
    ctd_path = str(Path("comic-text-detector").resolve())
    while ctd_path in sys.path:
        sys.path.remove(ctd_path)
    for k in list(sys.modules):
        if k == 'utils' or k.startswith('utils.'):
            del sys.modules[k]
        elif k in ('inference', 'basemodel') or k.startswith('basemodel.'):
            del sys.modules[k]

    # ─── PHASE 2: Character analysis ─────────────────────────
    print("\n" + "=" * 60)
    print("PHASE 2: Character Analysis (faces + CCIP + tags)")
    print("=" * 60)

    all_face_data = []  # (page_idx, panel_idx, face_idx, pil_crop)
    panel_face_map = {}  # (page_idx, panel_idx) -> list of face info

    for pi, pd in enumerate(page_data):
        for pnl_idx, panel in enumerate(pd["original_panels"]):
            faces = detect_faces_in_panel(panel)
            face_list = []
            for fi, (bbox, crop, score) in enumerate(faces):
                all_face_data.append((pi, pnl_idx, fi, crop))
                face_list.append({"key": (pi, pnl_idx, fi), "crop": crop, "score": score})
            panel_face_map[(pi, pnl_idx)] = face_list
            if faces:
                print(f"  Page {pd['name']} P{pnl_idx}: {len(faces)} faces")

    print(f"\n  Total faces: {len(all_face_data)}")

    # Cluster faces
    clusters, labels, diffs = cluster_faces(all_face_data)
    cluster_assignments = {}
    for idx, label in enumerate(labels):
        pi, pnl_idx, fi, _ = all_face_data[idx]
        cluster_assignments[(pi, pnl_idx, fi)] = label
    print(f"  Characters found: {len(clusters)}")

    # Tag faces + build profiles
    face_tags = {}
    for pi, pnl_idx, fi, crop in all_face_data:
        face_tags[(pi, pnl_idx, fi)] = tag_image(crop)

    character_profiles = build_character_profiles(clusters, all_face_data, face_tags)
    for cid, prof in character_profiles.items():
        gender = prof["gender"]
        app = list(prof["appearance"].keys())[:5]
        print(f"  Char {cid} ({gender}, {prof['count']} faces): {', '.join(app)}")

    # Tag full panels and generate prompts
    panel_prompts = {}
    for pi, pd in enumerate(page_data):
        for pnl_idx, panel in enumerate(pd["clean_panels"]):
            panel_rgb = cv2.cvtColor(panel, cv2.COLOR_BGR2RGB)
            panel_pil = Image.fromarray(panel_rgb)
            panel_tags = tag_image(panel_pil)
            faces_in_panel = panel_face_map.get((pi, pnl_idx), [])
            prompt = generate_prompt(panel_tags, faces_in_panel, character_profiles, cluster_assignments)
            panel_prompts[(pi, pnl_idx)] = prompt
            print(f"  Page {pd['name']} P{pnl_idx}: \"{prompt[:80]}...\"")

    # Free character analysis models
    gc.collect()
    torch.cuda.empty_cache()

    # ─── PHASE 3: Diffusion ──────────────────────────────────
    print("\n" + "=" * 60)
    print("PHASE 3: Diffusion (ControlNet Lineart + Refinement)")
    print("=" * 60)

    cn_pipe, refine_pipe = load_diffusion_pipelines()

    for pi, pd in enumerate(page_data):
        pd["diffused_panels"] = []
        for pnl_idx, clean_panel in enumerate(pd["clean_panels"]):
            prompt = panel_prompts[(pi, pnl_idx)]
            print(f"\n  Diffusing {pd['name']} P{pnl_idx} ({clean_panel.shape[1]}x{clean_panel.shape[0]})...")
            print(f"    Prompt: {prompt[:80]}")
            diffused = diffuse_panel(clean_panel, prompt, cn_pipe, refine_pipe)
            pd["diffused_panels"].append(diffused)

    del cn_pipe, refine_pipe
    gc.collect()
    torch.cuda.empty_cache()

    # ─── PHASE 4: Overlay bubbles + assemble pages ───────────
    print("\n" + "=" * 60)
    print("PHASE 4: Bubble Re-overlay + Page Assembly")
    print("=" * 60)

    for pi, pd in enumerate(page_data):
        final_panels = []
        for pnl_idx, (diffused, original) in enumerate(
            zip(pd["diffused_panels"], pd["original_panels"])
        ):
            bbox = pd["panel_bboxes"][pnl_idx]
            final = overlay_bubbles_on_diffused(
                diffused, original, pd["bubble_boxes"], bbox
            )
            final_panels.append(final)

        # Assemble full page
        assembled = assemble_page(pd["image"], pd["panel_bboxes"], final_panels)
        out_path = OUTPUT_DIR / f"{pd['name']}.png"
        cv2.imwrite(str(out_path), assembled)
        print(f"  Saved: {out_path}")

    print(f"\nDone! Final pages in {OUTPUT_DIR}/")

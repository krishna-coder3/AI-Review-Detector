"""Image forensics for product photos (heuristic signals, NOT a deep-learning detector).

Signals: AI-generator metadata, editing-software tags, EXIF presence, Content Credentials (C2PA),
Error Level Analysis (JPEG), AI-typical dimensions, and near-duplicate reuse via perceptual hash.
"""
import base64
import io

from PIL import ExifTags, Image, ImageChops, ImageEnhance, UnidentifiedImageError

AI_MARKERS = ("stable diffusion", "midjourney", "dall-e", "dalle", "comfyui", "automatic1111",
              "firefly", "novelai", "leonardo", "sdxl", "negative prompt")
EDIT_SOFTWARE = ("photoshop", "gimp", "canva", "lightroom", "snapseed", "picsart", "facetune", "pixlr", "affinity")
ALLOWED = {"JPEG", "PNG", "WEBP"}
REUSE_DISTANCE = 5   # max Hamming distance (of 64 bits) to call two images near-duplicates


def dhash(img: Image.Image, size: int = 8) -> str:
    px = list(img.convert("L").resize((size + 1, size), Image.LANCZOS).getdata())
    bits = 0
    for r in range(size):
        for c in range(size):
            bits = (bits << 1) | int(px[r * (size + 1) + c] > px[r * (size + 1) + c + 1])
    return f"{bits:016x}"


def hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def _ela(img: Image.Image, quality: int = 90):
    rgb = img.convert("RGB")
    w, h = rgb.size
    if w * h > 4_000_000:                                   # keep it fast: centre crop on 8px grid
        cw, ch = min(w, 1600), min(h, 1600)
        left, top = ((w - cw) // 16) * 8, ((h - ch) // 16) * 8
        rgb = rgb.crop((left, top, left + cw, top + ch))
    buf = io.BytesIO()
    rgb.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    diff = ImageChops.difference(rgb, Image.open(buf))
    peak = max(e[1] for e in diff.getextrema()) or 1
    vis = ImageEnhance.Brightness(diff).enhance(255.0 / peak)
    data = list(diff.convert("L").getdata())
    hi_ratio = sum(1 for d in data if d > peak * 0.6) / len(data)
    vis.thumbnail((600, 600))
    out = io.BytesIO()
    vis.save(out, "PNG")
    return hi_ratio, peak, "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def analyze_image(raw: bytes, known_hashes=(), filename: str = "") -> dict:
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise ValueError("Could not read this file as an image.")
    fmt = img.format
    if fmt not in ALLOWED:
        raise ValueError("Only JPEG, PNG and WEBP images are supported.")

    signals, risk = [], 0

    def add(name, detail, status, weight=0):
        nonlocal risk
        risk += weight
        signals.append({"name": name, "detail": detail, "status": status, "weight": weight})

    # 1. Metadata (PNG text chunks, EXIF Software, raw markers)
    meta_text = " ".join(f"{k} {v}" for k, v in img.info.items() if isinstance(v, (str, bytes))).lower()
    exif = img.getexif()
    exif_map = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
    software = str(exif_map.get("Software", "")).lower()
    haystack = meta_text + " " + software
    ai_hit = next((m for m in AI_MARKERS if m in haystack), None)
    if ai_hit:
        add("AI-generator metadata", f"Metadata mentions '{ai_hit}'.", "bad", 60)
    else:
        add("AI-generator metadata", "No known AI-tool markers in metadata (can be stripped easily).", "ok")

    edit_hit = next((e for e in EDIT_SOFTWARE if e in software), None)
    if edit_hit:
        add("Editing software", f"EXIF 'Software' tag mentions {edit_hit}. Editing is not proof of fakery.", "warn", 15)
    if exif_map.get("Make") or exif_map.get("Model"):
        add("Camera information", f"Camera: {exif_map.get('Make', '')} {exif_map.get('Model', '')}".strip(), "ok")
    else:
        add("Camera information", "No camera EXIF (common after upload/compression, weak signal).", "warn", 8)
    if b"c2pa" in raw[:200000].lower() or b"jumb" in raw[:200000].lower():
        add("Content Credentials", "A C2PA/JUMBF provenance manifest is embedded. Verify it with a C2PA tool.", "info")

    # 2. Error Level Analysis (meaningful mainly for JPEG)
    ela_img = None
    if fmt == "JPEG":
        hi, peak, ela_img = _ela(img)
        if hi > 0.08:
            add("Error Level Analysis", f"{hi:.1%} of pixels have high recompression error: uneven, possibly edited regions.", "bad", 20)
        elif hi > 0.03:
            add("Error Level Analysis", f"{hi:.1%} high-error pixels: mildly uneven compression.", "warn", 10)
        else:
            add("Error Level Analysis", f"{hi:.1%} high-error pixels: fairly uniform compression.", "ok")
    else:
        add("Error Level Analysis", f"Skipped: ELA is only reliable for JPEG (this is {fmt}).", "info")

    w, h = img.size
    if w >= 512 and h >= 512 and w % 64 == 0 and h % 64 == 0:
        add("Dimensions", f"{w}x{h} is a typical AI-generator size (weak signal).", "warn", 5)

    # 3. Near-duplicate reuse inside this platform
    digest = dhash(img)
    similar = [(fn, hamming(digest, hx)) for hx, fn in known_hashes if hamming(digest, hx) <= REUSE_DISTANCE]
    if similar:
        fn, dist = min(similar, key=lambda t: t[1])
        add("Image reuse", f"Looks like a previously analyzed image ('{fn}', distance {dist}/64). "
                           f"{len(similar)} match(es) found.", "bad", 25)
    else:
        add("Image reuse", "No near-duplicate among previously analyzed images.", "ok")

    risk = min(100, risk)
    score = 100 - risk
    if risk < 25:
        verdict, level, icon = "No Strong Warning Signs", "ok", "fa-circle-check"
    elif risk < 50:
        verdict, level, icon = "Some Suspicious Signals", "warn", "fa-triangle-exclamation"
    else:
        verdict, level, icon = "Likely Manipulated or Reused", "bad", "fa-circle-xmark"
    return {"score": score, "verdict": verdict, "level": level, "icon": icon, "signals": signals,
            "ela": ela_img, "dhash": digest, "format": fmt, "size": f"{w}x{h}",
            "kb": round(len(raw) / 1024), "filename": filename, "reused": len(similar)}

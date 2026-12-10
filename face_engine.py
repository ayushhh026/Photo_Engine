"""Core face indexing + search logic (no Streamlit imports)."""
from __future__ import annotations

import io
import json
import os
import time
import zipfile
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageOps

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_SIDE = 1920  # photos are downscaled to this before detection (speed)
EMB_FILE = "embeddings.npy"
META_FILE = "meta.json"
INFO_FILE = "info.json"


# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------
def list_local_images(folder: str, recursive: bool = True) -> list[Path]:
    root = Path(folder).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Folder not found: {root}")
    it = root.rglob("*") if recursive else root.glob("*")
    return sorted(
        p
        for p in it
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTS
        and not p.name.startswith(".")
    )


def read_image(src, max_side: int = MAX_SIDE):
    """Load an image (path or file-like), fix EXIF rotation, downscale.

    Returns (bgr_array, orig_w, orig_h, scale) where scale = resized / original.
    """
    img = Image.open(src)
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    scale = 1.0
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    bgr = np.ascontiguousarray(np.asarray(img)[:, :, ::-1])
    return bgr, w, h, scale


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def _providers():
    import onnxruntime as ort

    if "CUDAExecutionProvider" in ort.get_available_providers():
        return ["CUDAExecutionProvider", "CPUExecutionProvider"], 0
    return ["CPUExecutionProvider"], -1


def load_model(det_size: int = 1280, model_name: str = "buffalo_l"):
    """Load InsightFace (detector + ArcFace recognizer only, for speed)."""
    from insightface.app import FaceAnalysis

    providers, ctx_id = _providers()
    app = FaceAnalysis(
        name=model_name,
        allowed_modules=["detection", "recognition"],
        providers=providers,
    )
    app.prepare(ctx_id=ctx_id, det_size=(det_size, det_size))
    return app


# --------------------------------------------------------------------------
# Indexing
# --------------------------------------------------------------------------
def build_index(
    app,
    image_paths,
    index_dir,
    min_face_px: int = 20,
    det_size: int = 1280,
    source_desc: str = "",
    progress_cb: Optional[Callable[[int, int], None]] = None,
):
    """Detect + embed every face in every image and save to index_dir."""
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    embs, meta, failed = [], [], []
    n_noface = 0
    total = len(image_paths)

    for i, p in enumerate(image_paths, start=1):
        try:
            bgr, w, h, scale = read_image(p)
            faces = app.get(bgr)
        except Exception as e:  # unreadable / corrupt image
            failed.append((str(p), repr(e)))
            if progress_cb:
                progress_cb(i, total)
            continue

        kept = 0
        for f in faces:
            x1, y1, x2, y2 = [float(v) for v in f.bbox]
            if min(x2 - x1, y2 - y1) < min_face_px:
                continue
            emb = f.normed_embedding
            if emb is None:
                continue
            embs.append(np.asarray(emb, dtype=np.float32))
            meta.append(
                {
                    "photo": str(p),
                    # bbox stored in ORIGINAL image pixel coordinates
                    "bbox": [x1 / scale, y1 / scale, x2 / scale, y2 / scale],
                    "score": float(f.det_score),
                }
            )
            kept += 1
        if kept == 0:
            n_noface += 1
        if progress_cb:
            progress_cb(i, total)

    E = np.stack(embs).astype(np.float32) if embs else np.zeros((0, 512), np.float32)
    info = {
        "n_photos": total,
        "n_faces": int(len(meta)),
        "n_photos_without_faces": n_noface,
        "n_failed": len(failed),
        "det_size": det_size,
        "min_face_px": min_face_px,
        "source": source_desc,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    # embeddings written last: its mtime is used as the cache key by the UI
    (index_dir / META_FILE).write_text(json.dumps(meta))
    (index_dir / INFO_FILE).write_text(json.dumps(info, indent=2))
    np.save(index_dir / EMB_FILE, E)
    return info, failed


def load_index(index_dir):
    d = Path(index_dir)
    if not (d / EMB_FILE).exists() or not (d / META_FILE).exists():
        return None
    E = np.load(d / EMB_FILE)
    meta = json.loads((d / META_FILE).read_text())
    info = {}
    if (d / INFO_FILE).exists():
        info = json.loads((d / INFO_FILE).read_text())
    return E, meta, info


# --------------------------------------------------------------------------
# Searching
# --------------------------------------------------------------------------
def query_embedding(app, data: bytes):
    """Embed the largest face in a selfie. Returns None if no face found."""
    bgr, _, _, _ = read_image(io.BytesIO(data))
    faces = app.get(bgr)
    if not faces:
        return None
    f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    H, W = bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in f.bbox]
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
    crop = np.ascontiguousarray(bgr[y1:y2, x1:x2, ::-1])  # BGR -> RGB
    return {
        "embedding": np.asarray(f.normed_embedding, dtype=np.float32),
        "crop": crop,
        "n_faces": len(faces),
    }


def search(E: np.ndarray, meta: list, query_embs: list, threshold: float):
    """Return photos (best-matching face per photo) with similarity >= threshold."""
    if len(E) == 0 or not query_embs:
        return []
    Q = np.stack(query_embs).astype(np.float32)  # (q, 512)
    sims = (E @ Q.T).max(axis=1)  # best over all query selfies
    best: dict[str, tuple[float, int]] = {}
    for idx in np.where(sims >= threshold)[0]:
        photo = meta[idx]["photo"]
        s = float(sims[idx])
        if photo not in best or s > best[photo][0]:
            best[photo] = (s, int(idx))
    results = [
        {"photo": photo, "score": s, "bbox": meta[idx]["bbox"]}
        for photo, (s, idx) in best.items()
    ]
    results.sort(key=lambda r: r["score"], reverse=True)
    return results


# --------------------------------------------------------------------------
# Display helpers
# --------------------------------------------------------------------------
def render_match(path: str, bbox, highlight: bool = True, max_w: int = 900) -> bytes:
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, _ = img.size
    r = min(1.0, max_w / w)
    if r < 1.0:
        img = img.resize((round(img.width * r), round(img.height * r)), Image.LANCZOS)
    if highlight and bbox:
        d = ImageDraw.Draw(img)
        x1, y1, x2, y2 = [v * r for v in bbox]
        d.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=max(2, img.width // 250))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def make_zip(paths: list[str]) -> bytes:
    buf = io.BytesIO()
    seen = set()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for i, p in enumerate(paths):
            name = os.path.basename(p)
            if name in seen:
                name = f"{i}_{name}"
            seen.add(name)
            z.write(p, arcname=name)
    return buf.getvalue()


# --------------------------------------------------------------------------
# Albums (cluster all faces so each person gets their own album)
# --------------------------------------------------------------------------
ALBUMS_FILE = "albums.json"


CLUSTER_METHODS = {
    "agglomerative": "Agglomerative (average linkage)",
    "hdbscan": "HDBSCAN",
    "chinese_whispers": "Chinese Whispers",
}


def _agglomerative(E: np.ndarray, sim_threshold: float) -> np.ndarray:
    """Average-linkage on cosine distance: groups merge only while their
    *average* similarity stays >= sim_threshold. Needs O(n^2) memory."""
    from sklearn.cluster import AgglomerativeClustering

    return AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=1.0 - sim_threshold,
    ).fit_predict(E)


def _hdbscan(E: np.ndarray, sim_threshold: float) -> np.ndarray:
    """Density-based. Embeddings are L2-normalised, so euclidean distance is a
    monotonic function of cosine similarity (d^2 = 2 - 2*cos). Clusters closer
    than the distance matching sim_threshold are not split further. Faces that
    HDBSCAN calls noise become one-photo singletons (they end up 'unsorted')."""
    from sklearn.cluster import HDBSCAN

    eps = float(np.sqrt(max(2.0 - 2.0 * sim_threshold, 0.0)))
    labels = HDBSCAN(
        min_cluster_size=2,
        min_samples=2,
        metric="euclidean",
        cluster_selection_epsilon=eps,
    ).fit_predict(E).copy()
    nxt = int(labels.max()) + 1 if labels.size else 0
    for i in np.where(labels == -1)[0]:
        labels[i] = nxt
        nxt += 1
    return labels


def _chinese_whispers(
    E: np.ndarray, sim_threshold: float, iters: int = 20, seed: int = 0, chunk: int = 1024
) -> np.ndarray:
    """Graph clustering: faces are nodes, an edge joins two faces with
    similarity >= sim_threshold, and every node repeatedly adopts the label with
    the largest total edge weight among its neighbours."""
    n = len(E)
    nbrs: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for i0 in range(0, n, chunk):
        S = E[i0 : i0 + chunk] @ E.T
        rows, cols = np.nonzero(S >= sim_threshold)
        vals = S[rows, cols].tolist()
        for r, c, w in zip(rows.tolist(), cols.tolist(), vals):
            i = i0 + r
            if c > i:  # each undirected edge once
                nbrs[i].append((c, w))
                nbrs[c].append((i, w))
    labels = np.arange(n)
    rng = np.random.default_rng(seed)
    for _ in range(iters):
        changed = 0
        for i in rng.permutation(n):
            if not nbrs[i]:
                continue
            score: dict[int, float] = {}
            for j, w in nbrs[i]:
                lj = int(labels[j])
                score[lj] = score.get(lj, 0.0) + w
            best = max(score, key=score.get)
            if best != labels[i]:
                labels[i] = best
                changed += 1
        if changed == 0:
            break
    return np.unique(labels, return_inverse=True)[1]


def cluster_faces(
    E: np.ndarray, sim_threshold: float = 0.35, method: str = "agglomerative"
) -> np.ndarray:
    """Group face embeddings by person. Returns one integer label per face."""
    n = len(E)
    if n == 0:
        return np.zeros(0, dtype=int)
    if n == 1:
        return np.zeros(1, dtype=int)
    if method == "hdbscan" and n >= 3:
        return _hdbscan(E, sim_threshold)
    if method == "chinese_whispers":
        return _chinese_whispers(E, sim_threshold)
    return _agglomerative(E, sim_threshold)


def make_albums(
    E, meta, sim_threshold: float = 0.35, min_photos: int = 2, method: str = "agglomerative"
) -> dict:
    """Cluster faces; people seen in fewer than min_photos photos go to 'unsorted'."""
    labels = cluster_faces(E, sim_threshold, method)
    groups: dict[int, list[int]] = {}
    for i, lab in enumerate(labels):
        groups.setdefault(int(lab), []).append(i)

    items = sorted(
        ((len({meta[i]["photo"] for i in idxs}), idxs) for idxs in groups.values()),
        key=lambda t: -t[0],
    )
    albums, unsorted = [], []
    for n_photos, idxs in items:
        if n_photos >= min_photos:
            albums.append({"name": f"Person {len(albums) + 1}", "faces": idxs})
        else:
            unsorted.extend(idxs)
    return {
        "albums": albums,
        "unsorted": unsorted,
        "sim_threshold": sim_threshold,
        "min_photos": min_photos,
        "method": method,
    }


def _area(b) -> float:
    return max(b[2] - b[0], 0) * max(b[3] - b[1], 0)


def representative_face(faces: list[int], meta) -> int:
    """Pick the face used as the album cover (large + confidently detected)."""
    return max(faces, key=lambda i: _area(meta[i]["bbox"]) * meta[i]["score"])


def album_photos(faces: list[int], meta) -> list[dict]:
    """One entry per photo in the album (with the person's face box), by filename."""
    best: dict[str, tuple[float, list]] = {}
    for i in faces:
        m = meta[i]
        a = _area(m["bbox"])
        if m["photo"] not in best or a > best[m["photo"]][0]:
            best[m["photo"]] = (a, m["bbox"])
    return [{"photo": p, "bbox": v[1]} for p, v in sorted(best.items())]


def save_albums(index_dir, data: dict):
    (Path(index_dir) / ALBUMS_FILE).write_text(json.dumps(data))


def load_albums(index_dir, index_key: int):
    """Load saved albums; returns None if missing or made for an older index."""
    p = Path(index_dir) / ALBUMS_FILE
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    return d if d.get("index_key") == index_key else None


def render_face(path: str, bbox, size: int = 220, margin: float = 0.4) -> bytes:
    """Square-ish face thumbnail (album cover)."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1) * (1 + 2 * margin) / 2
    box = (
        max(int(cx - half), 0),
        max(int(cy - half), 0),
        min(int(cx + half), img.width),
        min(int(cy + half), img.height),
    )
    crop = img.crop(box)
    crop.thumbnail((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    crop.save(buf, "JPEG", quality=88)
    return buf.getvalue()

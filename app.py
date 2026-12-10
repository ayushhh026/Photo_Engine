"""Face Photo Finder - Streamlit UI.

Run:  streamlit run app.py

Optional environment variables:
  APP_PASSWORD   require this password before the app is usable
  READ_ONLY=1    hide the "Build index" tab (use when hosting a finished index)
"""
import hashlib
import hmac
import os
from pathlib import Path

import streamlit as st

import face_engine as fe

BASE = Path(__file__).resolve().parent
INDEX_DIR = BASE / "index_data"
DRIVE_CACHE = BASE / "drive_cache"
READ_ONLY = os.environ.get("READ_ONLY") == "1"
APP_PASSWORD = os.environ.get("APP_PASSWORD")

st.set_page_config(page_title="Face Photo Finder", page_icon="🔎", layout="wide")

# ---------------------------------------------------------------- password
if APP_PASSWORD and not st.session_state.get("authed"):
    st.title("🔎 Face Photo Finder")
    pw = st.text_input("Password", type="password")
    if pw:
        if hmac.compare_digest(pw.encode(), APP_PASSWORD.encode()):
            st.session_state["authed"] = True
            st.rerun()
        else:
            st.error("Wrong password")
    st.stop()


# ---------------------------------------------------------------- caching
@st.cache_resource(show_spinner="Loading face model (first run downloads ~280 MB)...")
def get_model(det_size: int):
    return fe.load_model(det_size)


@st.cache_resource(show_spinner=False)
def _load_index_cached(path: str, mtime_ns: int):
    return fe.load_index(path)


def get_index():
    p = INDEX_DIR / fe.EMB_FILE
    if not p.exists():
        return None
    return _load_index_cached(str(INDEX_DIR), p.stat().st_mtime_ns)


@st.cache_data(show_spinner=False, max_entries=400)
def cached_render(path: str, bbox: tuple, highlight: bool) -> bytes:
    return fe.render_match(path, list(bbox), highlight)


@st.cache_data(show_spinner=False, max_entries=1000)
def cached_face(path: str, bbox: tuple) -> bytes:
    return fe.render_face(path, list(bbox))


# ---------------------------------------------------------------- build tab
def build_tab():
    st.subheader("Build / update the index")
    st.caption(
        "Run this once per photo set. It finds every face in every photo and "
        "stores a numeric fingerprint for each. Photos never leave this machine "
        "(Drive photos are downloaded into a local cache folder)."
    )

    source = st.radio(
        "Photo source", ["Local folder", "Google Drive folder"], horizontal=True
    )

    folder = folder_in = cred_path = ""
    recursive = True
    if source == "Local folder":
        folder = st.text_input(
            "Folder path", placeholder=r"C:\Photos\Event   or   /home/me/event"
        )
        recursive = st.checkbox("Include subfolders", value=True)
    else:
        folder_in = st.text_input("Drive folder URL or ID")
        cred_path = st.text_input(
            "Service-account JSON file",
            value=os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "service_account.json"),
        )
        if cred_path and Path(cred_path).exists():
            from drive_utils import service_account_email

            email = service_account_email(cred_path)
            if email:
                st.info(f"Share your Drive folder (Viewer) with: `{email}`")

    with st.expander("Advanced"):
        det_size = st.select_slider(
            "Detection size (bigger finds smaller faces, but slower)",
            options=[640, 960, 1280, 1600],
            value=1280,
        )
        min_face = st.slider("Ignore faces smaller than (px)", 0, 80, 20)

    if not st.button("Build index", type="primary"):
        return

    bar = st.progress(0.0, text="Starting...")
    try:
        # ---- 1. collect image paths
        if source == "Local folder":
            if not folder.strip():
                st.error("Enter a folder path.")
                return
            paths = fe.list_local_images(folder, recursive)
            source_desc = str(Path(folder).expanduser())
            idx_offset, idx_span = 0.0, 1.0
        else:
            import drive_utils as du

            if not folder_in.strip():
                st.error("Enter a Drive folder URL or ID.")
                return
            if not Path(cred_path).exists():
                st.error(f"Credentials file not found: {cred_path}")
                return
            folder_id = du.parse_folder_id(folder_in)
            service = du.get_service(cred_path)
            bar.progress(0.0, text="Listing Drive folder...")
            files = du.list_images(service, folder_id)
            if not files:
                st.error(
                    "No supported images found. Check the folder ID and that the "
                    "folder is shared with the service-account email."
                )
                return

            def dl_cb(i, n, name):
                bar.progress(min(0.5 * i / n, 0.5), text=f"Downloading {i}/{n}: {name}")

            paths, dl_failed = du.sync_folder(service, files, DRIVE_CACHE, dl_cb)
            if dl_failed:
                with st.expander(f"{len(dl_failed)} Drive downloads failed"):
                    for name, err in dl_failed:
                        st.write(f"{name}: {err}")
            source_desc = f"Google Drive folder {folder_id}"
            idx_offset, idx_span = 0.5, 0.5

        if not paths:
            st.error("No images found.")
            return

        # ---- 2. index
        app = get_model(det_size)

        def idx_cb(i, n):
            bar.progress(
                min(idx_offset + idx_span * i / n, 1.0), text=f"Indexing faces {i}/{n}"
            )

        info, failed = fe.build_index(
            app,
            paths,
            INDEX_DIR,
            min_face_px=min_face,
            det_size=det_size,
            source_desc=source_desc,
            progress_cb=idx_cb,
        )
        bar.progress(1.0, text="Done")
        st.success(
            f"Indexed {info['n_photos']} photos -> {info['n_faces']} faces "
            f"({info['n_photos_without_faces']} photos had no usable face)."
        )
        if failed:
            with st.expander(f"{len(failed)} images could not be read"):
                for p, err in failed:
                    st.write(f"{p}: {err}")
    except Exception as e:
        st.error(f"Build failed: {e}")


# ---------------------------------------------------------------- search tab
def search_tab():
    idx = get_index()
    if idx is None:
        st.info("No index yet. Open the **Build / update index** tab first.")
        return
    E, meta, info = idx
    st.caption(
        f"Index: {info.get('n_photos', '?')} photos, {len(meta)} faces "
        f"(built {info.get('built_at', '?')})"
    )

    mode = st.radio("Your selfie", ["Upload", "Use camera"], horizontal=True)
    selfies = []
    if mode == "Upload":
        ups = st.file_uploader(
            "Upload 1-3 clear photos of the SAME person",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
        )
        selfies = [u.getvalue() for u in (ups or [])]
    else:
        cam = st.camera_input("Take a selfie")
        if cam:
            selfies = [cam.getvalue()]

    c1, c2, c3 = st.columns(3)
    threshold = c1.slider(
        "Match strictness",
        0.20,
        0.80,
        0.40,
        0.01,
        help="Higher = stricter. Raise it if wrong people appear, lower it if you miss photos.",
    )
    max_results = c2.number_input("Max photos to show", 6, 500, 60, step=6)
    n_cols = c3.slider("Columns", 2, 5, 3)
    highlight = st.checkbox("Draw a box around the matched face", value=True)

    if not selfies:
        st.info("Add a selfie to start searching.")
        return

    model = get_model(int(info.get("det_size", 1280)))
    query_embs, crops = [], []
    for i, data in enumerate(selfies, start=1):
        try:
            q = fe.query_embedding(model, data)
        except Exception as e:
            st.warning(f"Selfie {i} could not be read: {e}")
            continue
        if q is None:
            st.warning(f"No face found in selfie {i}. Try a clearer, front-facing photo.")
            continue
        if q["n_faces"] > 1:
            st.warning(f"Selfie {i} has {q['n_faces']} faces; using the largest one.")
        query_embs.append(q["embedding"])
        crops.append(q["crop"])

    if not query_embs:
        return

    st.write("Face(s) used for the search:")
    cols = st.columns(max(len(crops), 6))
    for col, crop in zip(cols, crops):
        col.image(crop, width=110)

    results = fe.search(E, meta, query_embs, threshold)
    st.subheader(f"{len(results)} photo(s) found")
    if not results:
        st.info("No matches. Try lowering the strictness slider or adding another selfie.")
        return

    shown = results[: int(max_results)]
    if len(results) > len(shown):
        st.caption(f"Showing the top {len(shown)} by similarity. Raise 'Max photos to show' for more.")

    grid = st.columns(n_cols)
    for i, r in enumerate(shown):
        with grid[i % n_cols]:
            try:
                img = cached_render(r["photo"], tuple(r["bbox"]), highlight)
                st.image(img, caption=f"{Path(r['photo']).name}  |  similarity {r['score']:.2f}")
            except Exception as e:
                st.caption(f"Could not open {Path(r['photo']).name}: {e}")

    # ---- download all matches
    all_paths = [r["photo"] for r in results if Path(r["photo"]).exists()]
    key = hashlib.md5("|".join(all_paths).encode()).hexdigest()
    if st.button(f"Prepare ZIP of all {len(all_paths)} matches"):
        with st.spinner("Zipping..."):
            st.session_state["zip"] = (key, fe.make_zip(all_paths))
    z = st.session_state.get("zip")
    if z and z[0] == key:
        st.download_button(
            "Download ZIP", z[1], file_name="my_photos.zip", mime="application/zip"
        )


# ---------------------------------------------------------------- albums tab
def _clear_name_widgets():
    for k in [k for k in st.session_state if k.startswith("name_")]:
        del st.session_state[k]


def _rename_cb(album_i: int, index_key: int):
    data = fe.load_albums(INDEX_DIR, index_key)
    if data and album_i < len(data["albums"]):
        new = st.session_state.get(f"name_{album_i}", "").strip()
        if new:
            data["albums"][album_i]["name"] = new
            fe.save_albums(INDEX_DIR, data)


def albums_tab():
    idx = get_index()
    if idx is None:
        st.info("No index yet. Open the **Build / update index** tab first.")
        return
    E, meta, info = idx
    index_key = (INDEX_DIR / fe.EMB_FILE).stat().st_mtime_ns
    can_edit = not READ_ONLY

    if can_edit:
        c0, c1, c2 = st.columns(3)
        method = c0.selectbox(
            "Grouping method",
            options=list(fe.CLUSTER_METHODS),
            format_func=lambda m: fe.CLUSTER_METHODS[m],
            help="Agglomerative: conservative, rarely mixes people, may split one person. "
            "HDBSCAN: density based, handles very uneven group sizes. "
            "Chinese Whispers: graph voting, copes with pose changes but can chain people together. "
            "Re-creating albums resets names, so compare methods before renaming.",
        )
        sim = c1.slider(
            "Grouping strictness",
            0.20,
            0.70,
            0.35,
            0.01,
            help="Higher = stricter (more, smaller albums; one person may be split). "
            "Lower = looser (fewer albums; different people may be mixed).",
        )
        min_photos = c2.number_input(
            "Minimum photos for an album",
            1,
            20,
            2,
            help="People who appear in fewer photos than this stay 'unsorted'. Use 1 to see everyone.",
        )
        if len(E) > 10000:
            st.warning(
                f"{len(E)} faces is a lot: grouping needs several GB of RAM and may be slow."
            )
        if st.button("Create / re-create albums", type="primary"):
            with st.spinner("Grouping faces by person..."):
                new = fe.make_albums(E, meta, sim, int(min_photos), method)
                new["index_key"] = index_key
                fe.save_albums(INDEX_DIR, new)
            _clear_name_widgets()
            st.session_state.pop("open_album", None)

    data = fe.load_albums(INDEX_DIR, index_key)
    if data is None:
        st.info(
            "No albums yet for the current index. Click **Create / re-create albums**."
            if can_edit
            else "No albums have been created yet."
        )
        return
    albums = data["albums"]
    st.caption(
        f"{len(albums)} albums using {fe.CLUSTER_METHODS.get(data.get('method', 'agglomerative'))}. "
        f"{len(data['unsorted'])} faces belong to people who appear in "
        f"fewer than {data['min_photos']} photo(s) and are left unsorted."
    )

    def n_photos(a):
        return len({meta[i]["photo"] for i in a["faces"]})

    # ---- merge split albums
    if can_edit and len(albums) > 1:
        with st.expander("Merge albums (if one person got split into several)"):
            picked = st.multiselect(
                "Select albums of the same person",
                options=list(range(len(albums))),
                format_func=lambda i: f"{albums[i]['name']} ({n_photos(albums[i])} photos)",
            )
            if st.button("Merge selected") and len(picked) >= 2:
                keep = picked[0]
                merged = sorted({f for i in picked for f in albums[i]["faces"]})
                data["albums"] = [
                    {"name": albums[keep]["name"], "faces": merged} if i == keep else a
                    for i, a in enumerate(albums)
                    if i == keep or i not in picked
                ]
                fe.save_albums(INDEX_DIR, data)
                _clear_name_widgets()
                st.session_state.pop("open_album", None)
                st.rerun()

    # ---- album covers
    per_row = 6
    for start in range(0, len(albums), per_row):
        cols = st.columns(per_row)
        for j, col in enumerate(cols):
            ai = start + j
            if ai >= len(albums):
                break
            a = albums[ai]
            rep = meta[fe.representative_face(a["faces"], meta)]
            with col:
                try:
                    st.image(cached_face(rep["photo"], tuple(rep["bbox"])))
                except Exception:
                    st.caption("(cover unavailable)")
                st.caption(f"**{a['name']}** | {n_photos(a)} photos")
                if st.button("Open", key=f"open_{ai}"):
                    st.session_state["open_album"] = ai

    # ---- open album
    sel = st.session_state.get("open_album")
    if sel is None or sel >= len(albums):
        return
    a = albums[sel]
    photos = fe.album_photos(a["faces"], meta)
    st.divider()
    if can_edit:
        st.text_input(
            "Album name",
            value=a["name"],
            key=f"name_{sel}",
            on_change=_rename_cb,
            args=(sel, index_key),
        )
    else:
        st.subheader(a["name"])
    st.write(f"{len(photos)} photos")

    n_cols = st.slider("Columns", 2, 5, 4, key="album_cols")
    highlight = st.checkbox("Draw a box around the face", value=False, key="album_hl")
    grid = st.columns(n_cols)
    for i, p in enumerate(photos):
        with grid[i % n_cols]:
            try:
                st.image(
                    cached_render(p["photo"], tuple(p["bbox"]), highlight),
                    caption=Path(p["photo"]).name,
                )
            except Exception as e:
                st.caption(f"Could not open {Path(p['photo']).name}: {e}")

    paths = [p["photo"] for p in photos if Path(p["photo"]).exists()]
    zkey = hashlib.md5(("album|" + "|".join(paths)).encode()).hexdigest()
    if st.button(f"Prepare ZIP of this album ({len(paths)} photos)"):
        with st.spinner("Zipping..."):
            st.session_state["album_zip"] = (zkey, fe.make_zip(paths))
    z = st.session_state.get("album_zip")
    if z and z[0] == zkey:
        st.download_button(
            "Download album ZIP",
            z[1],
            file_name=f"{a['name'].replace(' ', '_')}.zip",
            mime="application/zip",
        )


# ---------------------------------------------------------------- layout
st.title("🔎 Face Photo Finder")
if READ_ONLY:
    tab_search, tab_albums = st.tabs(["Find my photos", "Albums"])
    with tab_search:
        search_tab()
    with tab_albums:
        albums_tab()
else:
    tab_search, tab_albums, tab_build = st.tabs(
        ["Find my photos", "Albums", "Build / update index"]
    )
    with tab_search:
        search_tab()
    with tab_albums:
        albums_tab()
    with tab_build:
        build_tab()

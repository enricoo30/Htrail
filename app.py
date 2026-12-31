import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import fitz  # PyMuPDF
import pandas as pd
import streamlit as st
from openai import OpenAI
from st_aggrid import AgGrid, GridOptionsBuilder, GridUpdateMode

# ---------------------------------------------------------------------------
# Page Config & Constants
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Math Auto-Grader & Item Generator",
    page_icon="📝",
    layout="wide",
)

BASE_AUTOSAVE_DIR = "grading_autosave"
os.makedirs(BASE_AUTOSAVE_DIR, exist_ok=True)

st.title("📝 Math Auto-Grader & Follow-Up Item Generator")
st.caption("Direct Visual Rubric • Drag-and-Drop Reordering • Parallel Grading + Checkpoint Resume • LaTeX-to-PDF Item Generation")

# ---------------------------------------------------------------------------
# Presets & Dynamic Model Fetchers (OpenRouter, Poe)
# ---------------------------------------------------------------------------
FRONTIER_PROVIDERS = (
    "moonshotai/",
    "google/",
    "openai/",
    "anthropic/",
    "deepseek/",
    "qwen/",
    "z-ai/",
    "minimax/",
    "x-ai/",
)

FALLBACK_OPENROUTER_MODELS = {
    "Kimi K3.2 Flash (moonshotai/kimi-k3.2-flash)": "moonshotai/kimi-k3.2-flash",
    "Kimi K3.1 Pro (moonshotai/kimi-k3.1-pro)": "moonshotai/kimi-k3.1-pro",
    "DeepSeek V4.1 Flash (deepseek/deepseek-v4.1-flash)": "deepseek/deepseek-v4.1-flash",
    "GLM 5.3 Flash (z-ai/glm-5.3-flash)": "z-ai/glm-5.3-flash",
    "Gemini 2.5 Pro (google/gemini-2.5-pro)": "google/gemini-2.5-pro",
    "GPT-4o (openai/gpt-4o)": "openai/gpt-4o",
    "Claude Sonnet 4 (anthropic/claude-sonnet-4)": "anthropic/claude-sonnet-4",
}

FALLBACK_POE_MODELS = {
    "Gemini-3.1-Pro": "Gemini-3.1-Pro",
    "Gemini-2.5-Pro": "Gemini-2.5-Pro",
    "Gemini-2.5-Flash": "Gemini-2.5-Flash",
    "Claude-Sonnet-4": "Claude-Sonnet-4",
    "GPT-4o": "GPT-4o",
    "GPT-4.1": "GPT-4.1",
}

PRESETS = {
    "OpenRouter": {"base_url": "https://openrouter.ai/api/v1"},
    "Poe": {"base_url": "https://api.poe.com/v1"},
    "Other (Custom)": {"base_url": ""},
}


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_openrouter_vision_models() -> Dict[str, str]:
    """Fetch frontier multimodal (image-input) models from OpenRouter."""
    url = "https://openrouter.ai/api/v1/models?input_modalities=image&sort=most-popular"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "MathAutoGrader/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = payload.get("data", [])

        options: Dict[str, str] = {}
        for m in models:
            mid = m.get("id", "")
            if not mid.startswith(FRONTIER_PROVIDERS):
                continue
            if any(tag in mid.lower() for tag in (":batch", ":extended")):
                continue

            arch = m.get("architecture", {}) or {}
            in_mods = arch.get("input_modalities", []) or []
            modality_str = str(arch.get("modality", "")).lower()
            if "image" not in in_mods and "image" not in modality_str:
                continue

            name = m.get("name", mid)
            short_name = name.split(":", 1)[-1].strip() if ":" in name else name
            options[f"{short_name} ({mid})"] = mid

        return options if options else FALLBACK_OPENROUTER_MODELS.copy()
    except Exception:
        return FALLBACK_OPENROUTER_MODELS.copy()


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_poe_models(poe_api_key: str) -> Tuple[Dict[str, str], str]:
    """Fetch live models from Poe's /v1/models endpoint using the OpenAI SDK."""
    if not poe_api_key.strip():
        return FALLBACK_POE_MODELS.copy(), "Enter your Poe API key to load the full live catalog."
    try:
        client = OpenAI(base_url="https://api.poe.com/v1", api_key=poe_api_key.strip(), timeout=10.0)
        resp = client.models.list()
        options = {m.id: m.id for m in resp.data if getattr(m, "id", None)}
        if options:
            return options, ""
        return FALLBACK_POE_MODELS.copy(), "Poe returned an empty list; showing fallback models."
    except Exception as e:
        return FALLBACK_POE_MODELS.copy(), f"Could not fetch live Poe catalog ({e}); showing fallback."


def render_model_selector(
    label: str,
    key_prefix: str,
    filtered_map: Dict[str, str],
    full_map: Dict[str, str],
    use_dropdown: bool,
) -> str:
    """Render a filtered dropdown (defaulting to empty) or manual text input."""
    empty_label = "-- Select a model --"
    custom_label = "✏️ Custom Model ID..."

    if not use_dropdown:
        return st.text_input(
            label,
            key=f"{key_prefix}_custom",
            placeholder="Enter model ID...",
        ).strip()

    current_val = st.session_state.get(f"{key_prefix}_select", empty_label)
    display_map = dict(filtered_map)
    if current_val in full_map and current_val not in display_map:
        display_map = {current_val: full_map[current_val], **display_map}

    labels = [empty_label] + list(display_map.keys()) + [custom_label]
    if current_val not in labels:
        st.session_state[f"{key_prefix}_select"] = empty_label

    selected_label = st.selectbox(label, labels, key=f"{key_prefix}_select")

    if selected_label == empty_label:
        return ""
    if selected_label == custom_label:
        return st.text_input(
            f"Enter custom ID for {label}",
            key=f"{key_prefix}_custom",
            placeholder="e.g., provider/model-slug",
        ).strip()
    return display_map[selected_label]


# ---------------------------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Model Configuration")

    preset_name = st.selectbox("Provider Preset", list(PRESETS.keys()))

    if st.session_state.get("last_preset") != preset_name:
        st.session_state["last_preset"] = preset_name
        st.session_state["base_url"] = PRESETS[preset_name]["base_url"]
        st.session_state["model_search_query"] = ""
        for prefix in ("ocr", "grader", "item_gen"):
            st.session_state[f"{prefix}_select"] = "-- Select a model --"
            st.session_state[f"{prefix}_custom"] = ""

    base_url = st.text_input(
        "API Base URL",
        key="base_url",
        placeholder="https://api.example.com/v1",
    )
    api_key = st.text_input(
        "API Key",
        type="password",
        key="api_key",
        placeholder="Enter API key...",
    )

    use_dropdown = preset_name in ("OpenRouter", "Poe")

    st.subheader("Stage-Specific Models")

    if use_dropdown:
        c_search, c_ref = st.columns([5, 1], vertical_alignment="bottom")
        with c_search:
            search_q = st.text_input(
                "🔍 Search Models",
                placeholder="Filter (e.g., kimi, gemini, claude)...",
                key="model_search_query",
            ).strip().lower()
        with c_ref:
            if st.button("🔄", help="Reload model catalog", use_container_width=True):
                fetch_openrouter_vision_models.clear()
                fetch_poe_models.clear()
                st.rerun()
    else:
        search_q = ""

    if preset_name == "OpenRouter":
        model_options = fetch_openrouter_vision_models()
    elif preset_name == "Poe":
        model_options, poe_note = fetch_poe_models(api_key)
        if poe_note:
            st.caption(f"ℹ️ {poe_note}")
    else:
        model_options = {}

    if use_dropdown:
        if search_q:
            filtered_options = {
                lbl: mid for lbl, mid in model_options.items()
                if search_q in lbl.lower() or search_q in mid.lower()
            }
            st.caption(f"Found {len(filtered_options)} matching model(s)")
        else:
            filtered_options = dict(list(model_options.items())[:15])
            if model_options:
                st.caption(f"Showing top {len(filtered_options)} of {len(model_options)} models — search to see more")
    else:
        filtered_options = {}

    ocr_model = render_model_selector("Step 1: OCR & Rubric", "ocr", filtered_options, model_options, use_dropdown)
    grader_model = render_model_selector("Step 2: Grader", "grader", filtered_options, model_options, use_dropdown)
    item_gen_model = render_model_selector("Step 4: Item Generator", "item_gen", filtered_options, model_options, use_dropdown)

    st.divider()
    st.header("📁 Exam Session")
    exam_name = st.text_input(
        "Exam / Folder Name",
        value="Default_Exam",
        help="Auto-saved student JSONs are stored in ./grading_autosave/<Exam_Name>/",
    )
    safe_exam_name = re.sub(r"[^a-zA-Z0-9_\-]", "_", exam_name.strip()) or "Default_Exam"
    CURRENT_EXAM_DIR = os.path.join(BASE_AUTOSAVE_DIR, safe_exam_name)
    os.makedirs(CURRENT_EXAM_DIR, exist_ok=True)
    st.caption(f"Save path: `./{BASE_AUTOSAVE_DIR}/{safe_exam_name}/`")

    st.divider()
    dpi_setting = st.slider(
        "Extraction & Grading DPI", min_value=140, max_value=260, value=200, step=20
    )
    max_workers = st.slider(
        "Parallel Workers (Step 1 & Step 2)", min_value=1, max_value=6, value=3, step=1
    )

# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def get_client() -> OpenAI:
    clean_url = base_url.strip()
    if not clean_url:
        st.error("Please enter an API Base URL in the left sidebar.")
        st.stop()

    clean_key = api_key.strip()
    if not clean_key:
        st.error("Please enter your API Key in the left sidebar.")
        st.stop()

    return OpenAI(
        base_url=clean_url,
        api_key=clean_key,
        timeout=120.0,
        max_retries=2,
        default_headers={
            "HTTP-Referer": "http://localhost:8501",
            "X-Title": "Local Math Auto-Grader",
        },
    )


def require_model(model_id: str, stage_label: str) -> str:
    if not model_id.strip():
        st.error(f"Please select or enter a model for **{stage_label}** in the left sidebar.")
        st.stop()
    return model_id.strip()


def pdf_to_base64_images(
    pdf_bytes: bytes, dpi: int = 200, fmt: str = "png", jpg_quality: int = 85
) -> List[str]:
    """Convert each page of a PDF into a base64-encoded image string."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    images = []
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    for page in doc:
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        if fmt.lower() in ("jpg", "jpeg"):
            img_bytes = pix.tobytes("jpeg", jpg_quality=jpg_quality)
        else:
            img_bytes = pix.tobytes(fmt)
        images.append(base64.b64encode(img_bytes).decode("utf-8"))
    doc.close()
    return images


def pdf_to_safe_jpegs(pdf_bytes: bytes, dpi: int = 200, max_b64_chars: int = 20_000_000) -> List[str]:
    """Render PDF pages to JPEG and auto-step down DPI so total payload stays under API limits."""
    current_dpi = dpi
    pages_b64 = pdf_to_base64_images(pdf_bytes, dpi=current_dpi, fmt="jpeg", jpg_quality=85)
    while sum(len(img) for img in pages_b64) > max_b64_chars and current_dpi > 100:
        current_dpi = max(100, current_dpi - 30)
        pages_b64 = pdf_to_base64_images(pdf_bytes, dpi=current_dpi, fmt="jpeg", jpg_quality=80)
    return pages_b64


def safe_json_loads(raw_content: str) -> List[Any]:
    r"""Parse JSON resiliently: handles LaTeX escapes, trailing text, wrapper dicts, and multiple JSON objects."""
    text = re.sub(r"<think>.*?</think>", "", raw_content or "", flags=re.DOTALL).strip()
    text = re.sub(r"```(?:json)?|```", "", text).strip()

    text = re.sub(
        r'\\(["\\/bfnrt]|u[0-9a-fA-F]{4})|\\',
        lambda m: m.group(0) if m.group(1) else r"\\",
        text,
    )

    decoder = json.JSONDecoder()
    results: List[Any] = []
    idx = 0
    length = len(text)

    while idx < length:
        next_arr = text.find("[", idx)
        next_obj = text.find("{", idx)
        starts = [p for p in (next_arr, next_obj) if p != -1]
        if not starts:
            break
        start = min(starts)

        try:
            obj, end = decoder.raw_decode(text, start)
            if isinstance(obj, list):
                results.extend(obj)
            elif isinstance(obj, dict):
                list_vals = [v for v in obj.values() if isinstance(v, list)]
                if list_vals and not any(k.lower() in ("question", "step", "step_id") for k in obj.keys()):
                    results.extend(list_vals[0])
                else:
                    results.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx = start + 1

    return results


def extract_latex_code(raw_content: str) -> str:
    """Strip reasoning tags and markdown fences to isolate pure compilable LaTeX."""
    text = re.sub(r"<think>.*?</think>", "", raw_content or "", flags=re.DOTALL).strip()
    fence_match = re.search(r"```(?:latex|tex)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()
    doc_match = re.search(r"(\\documentclass.*\\end\{document\})", text, flags=re.DOTALL)
    if doc_match:
        return doc_match.group(1).strip()
    return text


def compile_latex_to_pdf(tex_code: str) -> Tuple[Optional[bytes], str]:
    """Compile a LaTeX string to PDF bytes using local pdflatex."""
    if not shutil.which("pdflatex"):
        return None, "Local `pdflatex` was not found in PATH. Install TeX Live / MiKTeX, or download the .tex file below."

    with tempfile.TemporaryDirectory() as tmpdir:
        tex_path = os.path.join(tmpdir, "followup_exam.tex")
        pdf_path = os.path.join(tmpdir, "followup_exam.pdf")
        with open(tex_path, "w", encoding="utf-8") as f:
            f.write(tex_code)

        cmd = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "followup_exam.tex"]
        proc = subprocess.run(cmd, cwd=tmpdir, capture_output=True, text=True, timeout=60)

        if proc.returncode != 0 or not os.path.exists(pdf_path):
            log_tail = (proc.stdout or "")[-1200:]
            return None, f"pdflatex compilation failed:\n{log_tail}"

        with open(pdf_path, "rb") as f:
            return f.read(), ""


def normalize_top_question_id(raw_id: str) -> str:
    """Normalize '1', '1.', 'Q1(a)', 'Question 1' -> 'Q1' for reliable grouping."""
    m = re.search(r"\d+", str(raw_id))
    return f"Q{int(m.group(0))}" if m else str(raw_id).strip().upper()


def natural_sort_key(q_id: str) -> Tuple[int, str]:
    m = re.search(r"\d+", str(q_id))
    return (int(m.group(0)) if m else 9999, str(q_id).strip().lower())


def prepare_locked_rubric(df: pd.DataFrame) -> pd.DataFrame:
    """Clean rubric while strictly preserving the user's dragged row order, then assign Step_IDs."""
    clean_df = df[["Question", "Step", "Points", "Criteria"]].copy()
    clean_df["Question"] = clean_df["Question"].fillna("").astype(str).str.strip()
    clean_df["Step"] = clean_df["Step"].fillna("").astype(str).str.strip()
    clean_df["Criteria"] = clean_df["Criteria"].fillna("").astype(str).str.strip()
    clean_df["Points"] = pd.to_numeric(clean_df["Points"], errors="coerce").fillna(0.0)
    clean_df = clean_df[(clean_df["Question"] != "") & (clean_df["Step"] != "")]
    clean_df = clean_df.reset_index(drop=True)

    clean_df.insert(0, "Step_ID", [f"S{i + 1}" for i in range(len(clean_df))])
    return clean_df


def chat_completion_safe(
    client: OpenAI,
    model_id: str,
    messages: List[Dict[str, Any]],
    disable_reasoning: bool = False,
) -> str:
    """Wrapper that handles Kimi locked temperature and optional OpenRouter reasoning toggle."""
    clean_model = model_id.strip()
    kwargs: Dict[str, Any] = {
        "model": clean_model,
        "messages": messages,
    }
    if "kimi-k3.2-flash" not in clean_model.lower():
        kwargs["temperature"] = 0.0

    use_extra = disable_reasoning and ("openrouter.ai" in base_url.lower())
    if use_extra:
        kwargs["extra_body"] = {"reasoning": {"effort": "none"}}

    try:
        resp = client.chat.completions.create(**kwargs)
    except Exception:
        kwargs.pop("extra_body", None)
        kwargs.pop("temperature", None)
        resp = client.chat.completions.create(**kwargs)

    return resp.choices[0].message.content or ""


def get_student_autosave_path(student_name: str, exam_dir: str) -> str:
    safe_name = re.sub(r"[^a-zA-Z0-9_\-]", "_", student_name)
    return os.path.join(exam_dir, f"{safe_name}.json")


def save_student_result(result: Dict[str, Any], exam_dir: str) -> None:
    path = get_student_autosave_path(result["student"], exam_dir)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


def load_single_autosaved_result(student_name: str, exam_dir: str) -> Optional[Dict[str, Any]]:
    path = get_student_autosave_path(student_name, exam_dir)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def load_all_autosaved_results(exam_dir: str) -> List[Dict[str, Any]]:
    loaded = []
    if not os.path.exists(exam_dir):
        return loaded
    for fname in sorted(os.listdir(exam_dir)):
        if fname.endswith(".json"):
            try:
                with open(os.path.join(exam_dir, fname), "r", encoding="utf-8") as f:
                    loaded.append(json.load(f))
            except Exception:
                pass
    return loaded


def clear_autosaved_results(exam_dir: str) -> int:
    removed = 0
    if os.path.exists(exam_dir):
        for fname in os.listdir(exam_dir):
            if fname.endswith(".json"):
                try:
                    os.remove(os.path.join(exam_dir, fname))
                    removed += 1
                except Exception:
                    pass
    return removed


# ---------------------------------------------------------------------------
# STEP 1: 2-Pass Skim & Direct Visual Question-by-Question Rubric Extraction
# ---------------------------------------------------------------------------
def skim_single_page_for_questions(
    client: OpenAI, model_id: str, page_idx: int, b64_jpeg: str, doc_label: str
) -> Tuple[int, List[str]]:
    prompt = f"""Look at this single page of a mathematics {doc_label}.
Identify ONLY the top-level numbered questions that appear on this page (e.g., "Q1", "Q2", "Q3").

Rules:
1. Return ONLY a valid JSON array of top-level question IDs (e.g., ["Q1", "Q2"]).
2. Collapse sub-parts into their top-level number (e.g., if 3(a) and 3(b) appear, return "Q3").
3. If this is a cover page, title page, general instructions/guidelines page, or blank page with no numbered math questions, return [].
4. Do NOT transcribe the math or marking criteria—just list the question numbers.
"""
    raw = chat_completion_safe(
        client,
        model_id,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_jpeg}"}},
                ],
            }
        ],
        disable_reasoning=True,
    )
    found = safe_json_loads(raw)

    normalized = []
    for item in found:
        q_norm = normalize_top_question_id(str(item))
        if re.match(r"^Q\d+$", q_norm) and q_norm not in normalized:
            normalized.append(q_norm)
    return page_idx, normalized


def skim_pdf_question_map(
    client: OpenAI,
    model_id: str,
    pdf_bytes: bytes,
    doc_label: str,
    workers: int,
    progress_callback=None,
) -> Dict[str, List[int]]:
    low_res_jpegs = pdf_to_base64_images(pdf_bytes, dpi=110, fmt="jpeg")
    num_pages = len(low_res_jpegs)
    page_results: Dict[int, List[str]] = {}

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(skim_single_page_for_questions, client, model_id, idx, b64_jpg, doc_label)
            for idx, b64_jpg in enumerate(low_res_jpegs)
        ]
        done = 0
        for fut in as_completed(futures):
            p_idx, qs = fut.result()
            page_results[p_idx] = qs
            done += 1
            if progress_callback:
                progress_callback(done, num_pages)

    q_to_pages: Dict[str, List[int]] = {}
    for p_idx in range(num_pages):
        for q in page_results.get(p_idx, []):
            q_to_pages.setdefault(q, [])
            if p_idx not in q_to_pages[q]:
                q_to_pages[q].append(p_idx)
    return q_to_pages


def extract_single_question_rubric(
    client: OpenAI,
    model_id: str,
    top_q: str,
    q_pngs: List[str],
    s_pngs: List[str],
) -> List[Dict[str, Any]]:
    prompt = f"""Read the attached Question Paper and Marking Scheme page(s) for Question {top_q} (including any sub-parts).

Break down the marking scheme exactly as written. For each mark/step in the marking scheme, give it a clear, short step name (not just a number like 1, 2, 3) and the exact score assigned to it. Do NOT invent any rubric, steps, or marks that are not in the marking scheme. Focus only on Question {top_q}.

Return ONLY a valid JSON array where each item has these 4 keys:
- "Question": string (e.g., "{top_q}" or "{top_q}(a)")
- "Step": string (short descriptive name or printed mark label for this step)
- "Points": number (exact score assigned in the marking scheme)
- "Criteria": string (exact working or answer required from the marking scheme)
"""
    content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    if q_pngs:
        content.append({"type": "text", "text": f"--- QUESTION PAPER ({top_q}) ---"})
        for b64_png in q_pngs:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}})
    if s_pngs:
        content.append({"type": "text", "text": f"--- MARKING SCHEME ({top_q}) ---"})
        for b64_png in s_pngs:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}})

    raw_content = chat_completion_safe(
        client,
        model_id,
        messages=[{"role": "user", "content": content}],
        disable_reasoning=True,
    )
    data = safe_json_loads(raw_content)

    rows = []
    for item in data:
        if not isinstance(item, dict):
            continue
        q_val = str(item.get("Question") or item.get("question") or item.get("question_id") or top_q).strip()
        step_val = str(item.get("Step") or item.get("step") or item.get("description") or "").strip()
        pts_raw = item.get("Points", item.get("points", item.get("marks", item.get("score", 0.0))))
        try:
            pts_val = float(pts_raw)
        except (TypeError, ValueError):
            pts_val = 0.0
        crit_val = str(item.get("Criteria") or item.get("criteria") or item.get("answer") or "").strip()
        rows.append({"Question": q_val, "Step": step_val, "Points": pts_val, "Criteria": crit_val})
    return rows


# ---------------------------------------------------------------------------
# STEP 2: Single-Shot Rubric-First Direct Visual Grading (Step_ID Matched)
# ---------------------------------------------------------------------------
def parse_and_lock_grades(raw_content: str, locked_df: pd.DataFrame) -> Dict[str, Any]:
    """Parse AI grading JSON, matching by Step_ID first (then Question+Step fallback)."""
    data = safe_json_loads(raw_content)

    by_id = {}
    by_q_step = {}
    for s in data:
        if not isinstance(s, dict):
            continue
        sid = str(s.get("Step_ID") or s.get("step_id") or "").strip().upper()
        q_val = str(s.get("Question") or s.get("question") or "").strip().lower()
        step_val = str(s.get("Step") or s.get("step") or "").strip().lower()
        if sid:
            by_id[sid] = s
        if q_val and step_val:
            by_q_step[(q_val, step_val)] = s

    verified_steps = []
    for _, row in locked_df.iterrows():
        sid = str(row["Step_ID"]).strip().upper()
        q = str(row["Question"]).strip()
        step = str(row["Step"]).strip()
        max_pts = float(row["Points"])

        match = by_id.get(sid) or by_q_step.get((q.lower(), step.lower()), {})

        raw_score = match.get("awarded_score", match.get("score", match.get("awarded", 0.0)))
        try:
            raw_awarded = float(raw_score)
        except (TypeError, ValueError):
            raw_awarded = 0.0

        clamped = max(0.0, min(raw_awarded, max_pts))
        student_work = str(match.get("student_work") or "").strip()
        justification = (
            match.get("justification")
            or match.get("reason")
            or match.get("comment")
            or "Not graded / missing"
        )
        verified_steps.append(
            {
                "Step_ID": sid,
                "Question": q,
                "Step": step,
                "Student Work": student_work,
                "Awarded": clamped,
                "Max": max_pts,
                "Justification": str(justification),
            }
        )

    return {
        "steps": verified_steps,
        "total_awarded": sum(s["Awarded"] for s in verified_steps),
        "total_max": float(locked_df["Points"].sum()),
    }


def grade_directly_from_images(
    client: OpenAI, model_id: str, pdf_bytes: bytes, locked_df: pd.DataFrame, dpi: int
) -> Dict[str, Any]:
    """Direct Visual Grading: Read the locked rubric first, then grade student page JPEGs."""
    pages_b64 = pdf_to_safe_jpegs(pdf_bytes, dpi=dpi)
    rubric_json = json.dumps(locked_df.to_dict(orient="records"), ensure_ascii=False, indent=2)

    prompt = f"""STEP 1 — READ THE RUBRIC FIRST:
Carefully read and understand the entire Locked Rubric below before looking at the student's script. Pay close attention to each Step_ID, Question, Step, Criteria, and exact Points value.

=== LOCKED RUBRIC ===
{rubric_json}

STEP 2 — GRADE THE STUDENT SCRIPT:
Now look carefully at the attached images of the student's handwritten math worksheet and grade EVERY step strictly according to the rubric you just read.

Rules:
1. Ignore cover pages, title pages, and general exam instructions.
2. Ignore crossed-out work unless no replacement attempt exists.
3. Evaluate EVERY Step_ID in the rubric in order (do not skip any).
4. Award between 0 and the step's exact "Points" value.
5. Return ONLY a valid JSON array with one object per rubric step, using these exact keys in this order:
   - "Step_ID": exact Step_ID from rubric (e.g., "S1", "S2")
   - "Question": exact string from rubric
   - "Step": exact string from rubric
   - "student_work": brief transcription of what the student actually wrote for this step (or "Blank")
   - "justification": concise comparison of the student's work against the rubric criteria
   - "awarded_score": number
"""
    content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    for b64_img in pages_b64:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}})

    raw_content = chat_completion_safe(
        client,
        model_id,
        messages=[{"role": "user", "content": content}],
    )
    return parse_and_lock_grades(raw_content, locked_df)


# ---------------------------------------------------------------------------
# STEP 4: Score-Informed Follow-Up Item Generator (LaTeX -> PDF)
# ---------------------------------------------------------------------------
def build_question_level_summary(results: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, str]:
    """Build lean Question-Level numeric summary only (zero step-level rates, zero student work)."""
    n_students = len(results)
    totals = [r["total_awarded"] for r in results]
    total_max = results[0]["total_max"] if results else 0.0

    detail_rows = []
    for r in results:
        for s in r["steps"]:
            detail_rows.append({"Student": r["student"], **s})
    detail_df = pd.DataFrame(detail_rows)

    q_student = (
        detail_df.assign(Top_Q=detail_df["Question"].apply(normalize_top_question_id))
        .groupby(["Student", "Top_Q"], sort=False)[["Awarded", "Max"]]
        .sum()
        .reset_index()
    )
    q_student["Full_Credit"] = (q_student["Awarded"] >= q_student["Max"] - 1e-6).astype(float)

    q_perf = (
        q_student.groupby("Top_Q", sort=False)
        .agg(
            Mean_Score=("Awarded", "mean"),
            Max_Score=("Max", "first"),
            Full_Credit_Rate=("Full_Credit", "mean"),
        )
        .reset_index()
        .rename(columns={"Top_Q": "Question"})
    )
    q_perf["Mean_Score"] = q_perf["Mean_Score"].round(2)
    q_perf["Full Credit %"] = (q_perf["Full_Credit_Rate"] * 100).round(1)
    q_perf = q_perf[["Question", "Mean_Score", "Max_Score", "Full Credit %"]]

    lines = [
        f"Cohort Size: N = {n_students} student(s)",
        f"Overall Exam Score: Mean = {pd.Series(totals).mean():.2f} / {total_max:g}",
        "",
        "=== PER-QUESTION NUMERIC PERFORMANCE ===",
        q_perf.to_string(index=False),
    ]
    return q_perf, "\n".join(lines)


def generate_followup_items_latex(
    client: OpenAI,
    model_id: str,
    perf_summary_text: str,
    num_items: int,
    teacher_instructions: str,
    orig_q_pdf_bytes: Optional[bytes] = None,
    dpi: int = 160,
) -> str:
    """Generate a standalone, compilable LaTeX document with Questions + Marking Scheme."""
    instructions = (
        teacher_instructions.strip()
        if teacher_instructions.strip()
        else "Focus primarily on the questions where the class had lower full-credit rates and mean scores."
    )

    prompt = f"""You are a mathematics instructor authoring follow-up questions for your class based on their exam performance.

=== TEACHER INSTRUCTIONS (HIGHEST PRIORITY) ===
- Generate exactly {num_items} brand-new mathematics question(s).
- {instructions}

=== CLASS PERFORMANCE SUMMARY (QUESTION-LEVEL) ===
{perf_summary_text}

=== GUIDELINES ===
- If the Original Question Paper is attached, use it to understand what each question tested and to match the course level, rigor, and notation style—do NOT copy or merely swap numbers.
- Every generated item must be mathematically well-posed, self-contained, and have a verified worked solution and marking scheme.

=== STRICT OUTPUT FORMAT (COMPILABLE LATEX ONLY) ===
Return ONLY a complete, standalone, error-free LaTeX document starting with `\\documentclass[11pt,a4paper]{{article}}` and ending with `\\end{{document}}`.
- Use ONLY standard LaTeX packages: `amsmath`, `amssymb`, `geometry` (margin=1in), `enumitem`, `booktabs`, `array`. Do NOT use exotic packages, TikZ, or external images.
- Escape all special characters properly (`\\%`, `\\&`, `\\_`, etc.) so `pdflatex` compiles cleanly on the first try.
- Structure the document into two clean sections separated by `\\newpage`:
  1. **Section 1: Follow-Up Questions** — Numbered questions with total marks shown (e.g., `[8 marks]`), ready to print for students.
  2. **Section 2: Worked Solutions & Marking Scheme** — For each question, briefly note the Target Focus, provide the complete step-by-step Worked Solution, and include a clean `tabular` Marking Scheme (`Part | Step | Points | Criteria`) whose points sum to the question's total marks.
- Do NOT include any commentary or prose outside the LaTeX document.
"""
    content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]

    if orig_q_pdf_bytes:
        content.append(
            {"type": "text", "text": "--- ORIGINAL QUESTION PAPER (STYLE & SCOPE REFERENCE) ---"}
        )
        for b64_img in pdf_to_safe_jpegs(orig_q_pdf_bytes, dpi=dpi):
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}})

    raw = chat_completion_safe(
        client,
        model_id,
        messages=[{"role": "user", "content": content}],
    )
    return extract_latex_code(raw)


# ---------------------------------------------------------------------------
# STEP 1: Question Paper, Marking Scheme & Drag-and-Drop Rubric Editor
# ---------------------------------------------------------------------------
st.header("Step 1: Rubric Setup (Extract or Reload Saved Rubric)")

tab_extract, tab_reload = st.tabs(["📄 Extract from PDFs", "📂 Reload Saved Rubric (JSON)"])

with tab_extract:
    col1, col2 = st.columns(2)
    with col1:
        q_pdf = st.file_uploader("Question Paper (PDF)", type=["pdf"], key="q_pdf")
        if q_pdf is not None:
            st.session_state["q_pdf_bytes"] = q_pdf.getvalue()
    with col2:
        s_pdf = st.file_uploader("Marking Scheme (PDF)", type=["pdf"], key="s_pdf")

    if st.button("Skim & Build Step-by-Step Rubric", disabled=not (q_pdf and s_pdf)):
        active_ocr_model = require_model(ocr_model, "Step 1: OCR & Rubric")
        client = get_client()
        progress = st.progress(0.0)
        status = st.empty()

        try:
            q_bytes = q_pdf.getvalue()
            s_bytes = s_pdf.getvalue()
            st.session_state["q_pdf_bytes"] = q_bytes

            q_map = skim_pdf_question_map(
                client, active_ocr_model, q_bytes, "Question Paper", max_workers,
                progress_callback=lambda d, n: (
                    status.text(f"Pass 1 (Skim): Question Paper {d}/{n} pages..."),
                    progress.progress(0.20 * (d / n)),
                ),
            )
            s_map = skim_pdf_question_map(
                client, active_ocr_model, s_bytes, "Marking Scheme", max_workers,
                progress_callback=lambda d, n: (
                    status.text(f"Pass 1 (Skim): Marking Scheme {d}/{n} pages..."),
                    progress.progress(0.20 + 0.20 * (d / n)),
                ),
            )

            all_top_qs = sorted(set(q_map.keys()) | set(s_map.keys()), key=natural_sort_key)
            if not all_top_qs:
                raise ValueError("Pass 1 could not locate any numbered questions in either PDF.")

            st.session_state["step1_maps"] = {
                "Question Paper": {q: [p + 1 for p in q_map.get(q, [])] for q in all_top_qs},
                "Marking Scheme": {q: [p + 1 for p in s_map.get(q, [])] for q in all_top_qs},
            }

            status.text(f"Pass 2: Rendering full-DPI PNGs & extracting {len(all_top_qs)} question(s)...")
            q_high_pngs = pdf_to_base64_images(q_bytes, dpi=dpi_setting, fmt="png")
            s_high_pngs = pdf_to_base64_images(s_bytes, dpi=dpi_setting, fmt="png")

            rubric_by_q: Dict[str, List[Dict[str, Any]]] = {}
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_q = {
                    executor.submit(
                        extract_single_question_rubric,
                        client,
                        active_ocr_model,
                        top_q,
                        [q_high_pngs[p] for p in q_map.get(top_q, [])],
                        [s_high_pngs[p] for p in s_map.get(top_q, [])],
                    ): top_q
                    for top_q in all_top_qs
                }
                done = 0
                for fut in as_completed(future_to_q):
                    top_q = future_to_q[fut]
                    rubric_by_q[top_q] = fut.result()
                    done += 1
                    status.text(f"Pass 2: Extracted rubric for {done}/{len(all_top_qs)} question(s)...")
                    progress.progress(0.40 + 0.60 * (done / len(all_top_qs)))

            all_rows = [row for top_q in all_top_qs for row in rubric_by_q.get(top_q, [])]
            rubric_df = pd.DataFrame(all_rows, columns=["Question", "Step", "Points", "Criteria"])
            rubric_df["Points"] = pd.to_numeric(rubric_df["Points"], errors="coerce").fillna(0.0)

            st.session_state["rubric_df"] = rubric_df
            st.session_state["rubric_grid_ver"] = st.session_state.get("rubric_grid_ver", 0) + 1
            st.session_state["rubric_locked"] = False
            progress.progress(1.0)
            status.success(f"Step 1 complete! Extracted {len(rubric_df)} steps across {len(all_top_qs)} question(s).")
        except Exception as e:
            st.error(f"Step 1 failed: {e}")

with tab_reload:
    uploaded_rubric = st.file_uploader("Upload Saved Rubric (.json)", type=["json"], key="reload_rubric")
    if uploaded_rubric is not None and st.button("Load Saved Rubric"):
        try:
            loaded_records = json.load(uploaded_rubric)
            loaded_df = pd.DataFrame(loaded_records)
            for col in ["Question", "Step", "Points", "Criteria"]:
                if col not in loaded_df.columns:
                    raise ValueError(f"Missing column '{col}' in rubric JSON.")
            st.session_state["rubric_df"] = loaded_df[["Question", "Step", "Points", "Criteria"]].reset_index(drop=True)
            st.session_state["rubric_grid_ver"] = st.session_state.get("rubric_grid_ver", 0) + 1
            st.session_state["locked_rubric_df"] = prepare_locked_rubric(loaded_df)
            st.session_state["rubric_locked"] = True
            st.success(f"Loaded and locked {len(st.session_state['locked_rubric_df'])} rubric steps!")
        except Exception as e:
            st.error(f"Could not load rubric: {e}")

if "rubric_df" in st.session_state:
    st.subheader("📋 Verify, Edit & Drag-to-Reorder Rubric")
    st.caption(
        "Double-click any cell to edit. Grab the drag handle (`⋮⋮`) on the left of **Question** to drag any step into its exact position before locking."
    )

    gb = GridOptionsBuilder.from_dataframe(st.session_state["rubric_df"])
    gb.configure_default_column(editable=True, sortable=False, filter=False, resizable=True)
    gb.configure_column("Question", rowDrag=True, width=130)
    gb.configure_column("Step", width=220)
    gb.configure_column("Points", type=["numericColumn"], width=100)
    gb.configure_column("Criteria", flex=1, wrapText=True, autoHeight=True)
    gb.configure_selection(selection_mode="multiple", use_checkbox=True)
    gb.configure_grid_options(rowDragManaged=True, animateRows=True)

    grid_response = AgGrid(
        st.session_state["rubric_df"],
        gridOptions=gb.build(),
        update_mode=GridUpdateMode.MODEL_CHANGED | GridUpdateMode.SELECTION_CHANGED,
        fit_columns_on_grid_load=True,
        height=420,
        key=f"rubric_aggrid_{st.session_state.get('rubric_grid_ver', 0)}",
    )

    edited_df = pd.DataFrame(grid_response["data"])[["Question", "Step", "Points", "Criteria"]]
    selected_rows = grid_response.get("selected_rows")

    b_add, b_del, _ = st.columns([1, 1, 3])
    with b_add:
        if st.button("➕ Add Blank Step"):
            new_row = pd.DataFrame([{"Question": "Q1(a)", "Step": "New Step", "Points": 1.0, "Criteria": ""}])
            st.session_state["rubric_df"] = pd.concat([edited_df, new_row], ignore_index=True)
            st.session_state["rubric_grid_ver"] = st.session_state.get("rubric_grid_ver", 0) + 1
            st.rerun()
    with b_del:
        has_sel = selected_rows is not None and len(selected_rows) > 0
        if st.button("🗑️ Delete Selected", disabled=not has_sel):
            sel_df = pd.DataFrame(selected_rows)[["Question", "Step", "Points", "Criteria"]]
            keep_mask = ~edited_df.apply(tuple, axis=1).isin(sel_df.apply(tuple, axis=1))
            st.session_state["rubric_df"] = edited_df[keep_mask].reset_index(drop=True)
            st.session_state["rubric_grid_ver"] = st.session_state.get("rubric_grid_ver", 0) + 1
            st.rerun()

    total_exam_marks = float(pd.to_numeric(edited_df["Points"], errors="coerce").fillna(0.0).sum())
    c_metric, c_lock, c_save = st.columns([1, 1, 1])
    with c_metric:
        st.metric("Total Exam Marks", f"{total_exam_marks:g}")
    with c_lock:
        st.write("")
        if st.button("✅ Confirm & Lock Rubric", type="primary"):
            locked_df = prepare_locked_rubric(edited_df)
            st.session_state["locked_rubric_df"] = locked_df
            st.session_state["rubric_df"] = locked_df[["Question", "Step", "Points", "Criteria"]].copy()
            st.session_state["rubric_locked"] = True
            st.success(f"Locked {len(locked_df)} steps ({locked_df['Points'].sum():g} marks) in your exact order.")
    with c_save:
        st.write("")
        if st.session_state.get("rubric_locked"):
            rubric_json_bytes = st.session_state["locked_rubric_df"].to_json(orient="records", indent=2).encode("utf-8")
            st.download_button(
                "💾 Save Locked Rubric (JSON)",
                data=rubric_json_bytes,
                file_name=f"{safe_exam_name}_rubric.json",
                mime="application/json",
            )

# ---------------------------------------------------------------------------
# STEP 2: Parallel Student Grading + Checkpoint Resume
# ---------------------------------------------------------------------------
st.divider()
st.header(f"Step 2: Upload & Grade Student PDFs ({safe_exam_name})")

saved_files = [f for f in os.listdir(CURRENT_EXAM_DIR) if f.endswith(".json")] if os.path.exists(CURRENT_EXAM_DIR) else []

c_load_saved, c_clear_saved, _ = st.columns([1.2, 1.2, 2])
with c_load_saved:
    if saved_files and st.button(f"📂 Load {len(saved_files)} Saved Result(s)"):
        st.session_state["grading_results"] = load_all_autosaved_results(CURRENT_EXAM_DIR)
        st.success(f"Loaded {len(st.session_state['grading_results'])} saved result(s) from `{safe_exam_name}`.")
with c_clear_saved:
    if saved_files and st.button("🗑️ Clear Exam Auto-Save"):
        removed = clear_autosaved_results(CURRENT_EXAM_DIR)
        st.session_state.pop("grading_results", None)
        st.warning(f"Cleared {removed} saved file(s) from `{safe_exam_name}`.")
        st.rerun()

if not st.session_state.get("rubric_locked"):
    st.info("Lock or reload a Step 1 rubric first to enable grading.")
else:
    student_pdfs = st.file_uploader(
        "Upload Student Scripts (PDF)",
        type=["pdf"],
        accept_multiple_files=True,
        key="student_pdfs",
    )

    skip_existing = st.checkbox(
        "Skip already auto-saved students (Checkpoint & Resume)",
        value=True,
        help="If a student's JSON already exists in this exam's folder, load it instead of calling the API again.",
    )

    if st.button("🚀 Grade All Student PDFs in Parallel", type="primary", disabled=not student_pdfs):
        active_grader_model = require_model(grader_model, "Step 2: Grader")
        client = get_client()
        locked_df = st.session_state["locked_rubric_df"]

        results = []
        to_grade = []
        skipped_count = 0

        for f in student_pdfs:
            s_name = f.name.rsplit(".", 1)[0]
            if skip_existing:
                cached = load_single_autosaved_result(s_name, CURRENT_EXAM_DIR)
                if cached is not None:
                    results.append(cached)
                    skipped_count += 1
                    continue
            to_grade.append((s_name, f.getvalue()))

        overall_bar = st.progress(0.0)
        status_box = st.empty()
        total_to_grade = len(to_grade)

        if total_to_grade == 0:
            overall_bar.progress(1.0)
            status_box.success(f"All {skipped_count} student(s) loaded from `./{BASE_AUTOSAVE_DIR}/{safe_exam_name}/` (0 API calls).")
        else:
            def _grade_one(student_name: str, pdf_bytes: bytes) -> Dict[str, Any]:
                graded = grade_directly_from_images(client, active_grader_model, pdf_bytes, locked_df, dpi_setting)
                res = {
                    "student": student_name,
                    "total_awarded": graded["total_awarded"],
                    "total_max": graded["total_max"],
                    "steps": graded["steps"],
                }
                save_student_result(res, CURRENT_EXAM_DIR)
                return res

            status_box.text(
                f"Skipped {skipped_count} cached script(s). Grading {total_to_grade} remaining script(s) with {active_grader_model}..."
            )
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_name = {
                    executor.submit(_grade_one, s_name, pdf_bytes): s_name
                    for s_name, pdf_bytes in to_grade
                }
                done = 0
                for fut in as_completed(future_to_name):
                    s_name = future_to_name[fut]
                    try:
                        results.append(fut.result())
                    except Exception as e:
                        st.error(f"Error grading {s_name}: {e}")
                    done += 1
                    overall_bar.progress(done / total_to_grade)
                    status_box.text(f"Completed & auto-saved {done}/{total_to_grade} new script(s)...")

            status_box.success(
                f"Done! {len(results)} total student(s) ({skipped_count} resumed from disk, {total_to_grade} newly graded)."
            )

        results.sort(key=lambda r: r["student"])
        st.session_state["grading_results"] = results

# ---------------------------------------------------------------------------
# STEP 3: Results & CSV Export
# ---------------------------------------------------------------------------
if st.session_state.get("grading_results"):
    st.divider()
    st.header("Step 3: Results & Breakdown")

    results = st.session_state["grading_results"]

    summary_rows = [
        {
            "Student": r["student"],
            "Total Awarded": r["total_awarded"],
            "Total Max": r["total_max"],
            "Percentage (%)": round((r["total_awarded"] / r["total_max"]) * 100, 1)
            if r["total_max"] > 0
            else 0.0,
        }
        for r in results
    ]
    summary_df = pd.DataFrame(summary_rows)
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    detail_rows = []
    q_matrix_rows = []

    for r in results:
        steps_df = pd.DataFrame(r["steps"])
        q_row: Dict[str, Any] = {"Student": r["student"]}

        if not steps_df.empty:
            steps_df["Top_Q"] = steps_df["Question"].apply(normalize_top_question_id)
            q_totals = steps_df.groupby("Top_Q", sort=False)[["Awarded", "Max"]].sum().reset_index()
            for _, qr in q_totals.iterrows():
                q_row[qr["Top_Q"]] = qr["Awarded"]

        q_row["Total Awarded"] = r["total_awarded"]
        q_row["Total Max"] = r["total_max"]
        q_matrix_rows.append(q_row)

        for step in r["steps"]:
            detail_rows.append({"Student": r["student"], **step})

    q_matrix_df = pd.DataFrame(q_matrix_rows)
    detail_df = pd.DataFrame(detail_rows)

    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            "⬇️ Class Summary (CSV)",
            data=summary_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{safe_exam_name}_class_summary.csv",
            mime="text/csv",
        )
    with dl2:
        st.download_button(
            "⬇️ Question-Level Totals (CSV)",
            data=q_matrix_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{safe_exam_name}_question_totals.csv",
            mime="text/csv",
        )
    with dl3:
        st.download_button(
            "⬇️ Step-Level Breakdown (CSV)",
            data=detail_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{safe_exam_name}_step_breakdown.csv",
            mime="text/csv",
        )

    st.subheader("Per-Student Results")
    for r in results:
        with st.expander(f"📄 {r['student']} — {r['total_awarded']:g} / {r['total_max']:g}"):
            steps_df = pd.DataFrame(r["steps"])
            t_q, t_step = st.tabs(["📊 Question Totals", "🔍 Step-Level Breakdown"])

            with t_q:
                if not steps_df.empty:
                    q_summary = (
                        steps_df.assign(Question=steps_df["Question"].apply(normalize_top_question_id))
                        .groupby("Question", sort=False)[["Awarded", "Max"]]
                        .sum()
                        .reset_index()
                    )
                    st.dataframe(q_summary, use_container_width=True, hide_index=True)
                else:
                    st.info("No steps graded.")

            with t_step:
                st.dataframe(steps_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# STEP 4: Follow-Up Item Generator (LaTeX -> PDF Download Only)
# ---------------------------------------------------------------------------
if st.session_state.get("grading_results"):
    st.divider()
    st.header("Step 4: Generate Follow-Up Questions (PDF)")

    results = st.session_state["grading_results"]
    q_perf_df, perf_summary_text = build_question_level_summary(results)

    st.subheader("📊 Extracted Question-Level Performance")
    st.dataframe(q_perf_df, use_container_width=True, hide_index=True)

    c_num, c_attach = st.columns([1, 2])
    with c_num:
        num_items = st.number_input("Number of New Questions", min_value=1, max_value=10, value=3)
    with c_attach:
        st.write("")
        include_orig_q = st.checkbox(
            "Attach Original Question Paper (Style & Scope Reference)",
            value=bool(st.session_state.get("q_pdf_bytes")),
            disabled=not bool(st.session_state.get("q_pdf_bytes")),
        )

    teacher_instructions = st.text_area(
        "Teacher Instructions / Expectations",
        placeholder="e.g., Target the two lowest-scoring questions with slightly more scaffolding, keep each question worth 6–8 marks, and avoid proof-based parts.",
        height=100,
    )

    if st.button("✨ Generate Follow-Up PDF", type="primary"):
        active_item_model = require_model(item_gen_model, "Step 4: Item Generator")
        client = get_client()
        with st.spinner(f"Generating LaTeX with {active_item_model} & compiling PDF..."):
            try:
                tex_code = generate_followup_items_latex(
                    client=client,
                    model_id=active_item_model,
                    perf_summary_text=perf_summary_text,
                    num_items=int(num_items),
                    teacher_instructions=teacher_instructions,
                    orig_q_pdf_bytes=st.session_state.get("q_pdf_bytes") if include_orig_q else None,
                    dpi=min(dpi_setting, 160),
                )
                st.session_state["generated_tex"] = tex_code
                pdf_bytes, err_msg = compile_latex_to_pdf(tex_code)
                st.session_state["generated_pdf_bytes"] = pdf_bytes
                st.session_state["generated_pdf_error"] = err_msg
            except Exception as e:
                st.error(f"Item generation failed: {e}")

    if st.session_state.get("generated_pdf_bytes"):
        st.success("PDF ready! Click below to download the Questions & Marking Scheme.")
        dl_pdf, dl_tex = st.columns([1.5, 1])
        with dl_pdf:
            st.download_button(
                "⬇️ Download Questions & Marking Scheme (PDF)",
                data=st.session_state["generated_pdf_bytes"],
                file_name=f"{safe_exam_name}_followup_questions.pdf",
                mime="application/pdf",
                type="primary",
            )
        with dl_tex:
            st.download_button(
                "⬇️ Download Source (.tex)",
                data=st.session_state["generated_tex"].encode("utf-8"),
                file_name=f"{safe_exam_name}_followup_questions.tex",
                mime="application/x-tex",
            )
    elif st.session_state.get("generated_pdf_error"):
        st.error(st.session_state["generated_pdf_error"])
        if st.session_state.get("generated_tex"):
            st.download_button(
                "⬇️ Download LaTeX Source (.tex) for Overleaf",
                data=st.session_state["generated_tex"].encode("utf-8"),
                file_name=f"{safe_exam_name}_followup_questions.tex",
                mime="application/x-tex",
            )

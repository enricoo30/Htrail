# 📝 Math Auto-Grader & Follow-Up Item Generator

A locally-runnable Streamlit application for grading handwritten mathematics scripts against a structured marking scheme and generating targeted follow-up exam questions in LaTeX/PDF. All uploaded student scripts and auto-saved results stay strictly on your own computer.

## ✨ Features
1. **Step 1 — Visual Rubric Setup:** Extracts a step-by-step marking rubric from your Question Paper and Marking Scheme PDFs (or reloads a saved `.json` rubric). Supports inline editing and drag-and-drop row reordering before locking.
2. **Step 2 — Parallel Grading + Checkpoint Resume:** Grades handwritten student script PDFs directly from page images in parallel, automatically saving each student's JSON result locally so interrupted batches can resume without re-running completed scripts.
3. **Step 3 — Results & CSV Export:** Displays class summaries, per-question totals, and step-by-step breakdowns with justification, all downloadable as CSV files.
4. **Step 4 — Follow-Up Item Generation (LaTeX → PDF):** Generates new follow-up questions, worked solutions, and marking schemes based on class-level question performance, compiled directly to PDF (with `.tex` source download).

---

## 💻 Setup & Installation

### 1. Prerequisites
* **Python 3.9+** ([python.org/downloads](https://www.python.org/downloads/) — on Windows, check **"Add Python to PATH"** during installation).
* An API key from **OpenRouter**, **Poe**, or any OpenAI-compatible provider.

### 2. Download the Repository
Click the green **`<> Code`** button at the top of this page → **Download ZIP**, then unzip the folder on your computer.

### 3. Install Python Dependencies
Open a terminal (Command Prompt / PowerShell on Windows, or Terminal on macOS), navigate into the unzipped folder, and run:

```bash
pip install -r requirements.txt
```

### 4. (Optional) Enable Direct PDF Export in Step 4
`requirements.txt` only installs Python libraries. To compile generated LaTeX directly into PDFs on your computer, install a lightweight TeX distribution (`pdflatex`). If you skip this step, Step 4 will still provide a `.tex` download that you can upload directly to [Overleaf](https://www.overleaf.com).

* **Windows (Command Prompt / PowerShell):**
  ```bash
  winget install MiKTeX.MiKTeX
  ```
  *(Restart your terminal after installing; MiKTeX will automatically download any needed LaTeX packages on the first run.)*
* **macOS (Terminal, using [Homebrew](https://brew.sh)):**
  ```bash
  brew install --cask mactex-no-gui
  ```

### 5. Launch the App
```bash
streamlit run app.py
```

Your browser will open automatically at `http://localhost:8501`.

---

## 🚀 Quick Start
1. In the **left sidebar**, choose your **Provider Preset** (`OpenRouter`, `Poe`, or `Other (Custom)`) and enter your **API Key**.
2. Search and select a multimodal vision model for **Step 1 (OCR & Rubric)**, **Step 2 (Grader)**, and **Step 4 (Item Generator)**.
3. Enter an **Exam / Folder Name** — student grading checkpoints will auto-save locally to `./grading_autosave/<Exam_Name>/`.
4. Upload your **Question Paper** and **Marking Scheme** PDFs in Step 1, verify and lock the rubric, then upload student script PDFs in Step 2.

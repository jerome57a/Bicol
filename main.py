"""Phase 3 (Tasks 3.1 / 3.2): FastAPI middleware + web UI for the fine-tuned NLLB-200 + LoRA translator.

Run (locally or in Colab):
    pip install -r requirements.txt
    uvicorn main:app --host 0.0.0.0 --port 8000        # then open http://127.0.0.1:8000

Endpoints:
    POST /api/v1/translate   {"source_text","source_lang","target_lang"}
                             -> {"status","translated_text","confidence_score","inference_latency_ms","mode"}
    POST /api/v1/feedback    "Report Inaccurate Translation" -> stored in SQLite (feedback.db)
    GET  /api/v1/feedback    latest feedback rows (for checking / the report)
    GET  /api/v1/health      model mode and loaded adapters

Where the LoRA adapters come from (first match wins, per direction):
    1. env ADAPTER_BCL_ENG / ADAPTER_BCL_TGL = local folder OR Hugging Face repo id
    2. models/bcl-eng/adapter and models/bcl-tgl/adapter  (output of train.py)
    No adapter at all -> base model runs zero-shot ("mode": "zero-shot").
    BIKOL_MOCK=1      -> no model is loaded; placeholder output ("mode": "mock"), for UI work on a laptop.

Latency is measured around model.generate() only; model loading happens once at startup and is
not included. On a GPU the model runs in fp16 (T4 target: < 300 ms per sentence).
"""
import math
import os
import sqlite3
import time
from contextlib import asynccontextmanager, closing
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
DB_PATH = Path(os.environ.get("FEEDBACK_DB", ROOT / "feedback.db"))
BASE_MODEL = "facebook/nllb-200-distilled-600M"
MOCK = os.environ.get("BIKOL_MOCK") == "1"
NUM_BEAMS = int(os.environ.get("BIKOL_BEAMS", "4"))

# API language codes -> NLLB codes. NLLB has no Bikol code; Bikol is tagged Tagalog exactly as in training.
SOURCE_LANGS = {"bcl_North": "tgl_Latn"}
TARGET_LANGS = {"eng_Latn": "eng_Latn", "tgl_Latn": "tgl_Latn"}
ADAPTER_FOR_TARGET = {"eng_Latn": "bcl-eng", "tgl_Latn": "bcl-tgl"}
MAX_CHARS = 500


# --------------------------------------------------------------------------- model
def find_adapters():
    """Map direction -> local path or Hub repo id, following the order in the module docstring."""
    found = {}
    for direction in ADAPTER_FOR_TARGET.values():
        env = os.environ.get("ADAPTER_" + direction.replace("-", "_").upper())
        local = ROOT / "models" / direction / "adapter"
        if env:
            found[direction] = env
        elif (local / "adapter_config.json").exists():
            found[direction] = str(local)
    return found


class Translator:
    """Loads NLLB once and attaches one named LoRA adapter per direction; switches per request."""

    def __init__(self):
        self.mode, self.adapters, self.device = "mock", [], "cpu"
        if MOCK:
            return
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(BASE_MODEL)
        model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)

        found = find_adapters()
        if found:
            from peft import PeftModel
            names = list(found)
            model = PeftModel.from_pretrained(model, found[names[0]], adapter_name=names[0])
            for n in names[1:]:
                model.load_adapter(found[n], adapter_name=n)
            self.adapters, self.mode = names, "fine-tuned"
        else:
            self.mode = "zero-shot"
        model = model.to(self.device)
        if self.device == "cuda":
            model = model.half()   # fp16: roughly 2x faster generation on a T4
        self.model = model.eval()

    def translate(self, text, source_lang, target_lang):
        """Return (translation, confidence in [0, 1])."""
        if self.mode == "mock":
            return f"[mock translation to {target_lang}] {text}", 0.0
        if self.mode == "fine-tuned":
            adapter = ADAPTER_FOR_TARGET[target_lang]
            if adapter not in self.adapters:
                raise HTTPException(503, f"Adapter '{adapter}' is not loaded on this server.")
            self.model.set_adapter(adapter)

        self.tok.src_lang = SOURCE_LANGS[source_lang]
        enc = self.tok(text, return_tensors="pt", truncation=True, max_length=128).to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(
                **enc,
                forced_bos_token_id=self.tok.convert_tokens_to_ids(TARGET_LANGS[target_lang]),
                num_beams=NUM_BEAMS, max_new_tokens=96,
                return_dict_in_generate=True, output_scores=True,
            )
        translation = self.tok.decode(out.sequences[0], skip_special_tokens=True)
        # Confidence: beam search returns the length-normalised log-probability of the chosen output;
        # exp() turns it into the geometric-mean token probability (0-1). Greedy decoding has no
        # sequences_scores, so it is computed from the per-step scores instead.
        if getattr(out, "sequences_scores", None) is not None:
            confidence = math.exp(float(out.sequences_scores[0]))
        else:
            logp = [self.torch.log_softmax(s[0].float(), -1).max().item() for s in out.scores]
            confidence = math.exp(sum(logp) / max(len(logp), 1))
        return translation, confidence


# --------------------------------------------------------------------------- database
def init_db():
    with closing(sqlite3.connect(DB_PATH)) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            source_text TEXT NOT NULL,
            source_lang TEXT NOT NULL,
            target_lang TEXT NOT NULL,
            model_output TEXT NOT NULL,
            confidence_score REAL,
            model_mode TEXT,
            suggested_correction TEXT,
            comment TEXT)""")
        db.commit()


# --------------------------------------------------------------------------- schemas
class TranslateRequest(BaseModel):
    source_text: str = Field(..., min_length=1, max_length=MAX_CHARS)
    source_lang: str = "bcl_North"
    target_lang: str = "eng_Latn"


class FeedbackRequest(BaseModel):
    source_text: str = Field(..., min_length=1, max_length=MAX_CHARS)
    source_lang: str
    target_lang: str
    model_output: str = Field(..., max_length=2000)
    confidence_score: float | None = None
    suggested_correction: str | None = Field(None, max_length=2000)
    comment: str | None = Field(None, max_length=1000)


# --------------------------------------------------------------------------- app
translator: Translator | None = None


@asynccontextmanager
async def lifespan(_app):
    global translator
    init_db()
    translator = Translator()   # loaded once here, so request latency never includes model loading
    yield


app = FastAPI(title="Bikol (Caramoran) NMT API", version="1.0", lifespan=lifespan)


@app.post("/api/v1/translate")
def translate(req: TranslateRequest):
    if req.source_lang not in SOURCE_LANGS:
        raise HTTPException(400, f"source_lang must be one of {list(SOURCE_LANGS)}")
    if req.target_lang not in TARGET_LANGS:
        raise HTTPException(400, f"target_lang must be one of {list(TARGET_LANGS)}")
    text = req.source_text.strip()
    if not text:
        raise HTTPException(400, "source_text is empty")

    start = time.perf_counter()
    translated, confidence = translator.translate(text, req.source_lang, req.target_lang)
    latency_ms = round((time.perf_counter() - start) * 1000)
    return {
        "status": "success",
        "translated_text": translated,
        "confidence_score": round(confidence, 2),
        "inference_latency_ms": latency_ms,
        "mode": translator.mode,
    }


@app.post("/api/v1/feedback")
def add_feedback(req: FeedbackRequest):
    if req.source_lang not in SOURCE_LANGS or req.target_lang not in TARGET_LANGS:
        raise HTTPException(400, "unknown language code")
    with closing(sqlite3.connect(DB_PATH)) as db:
        db.execute(
            "INSERT INTO feedback (source_text, source_lang, target_lang, model_output, confidence_score,"
            " model_mode, suggested_correction, comment) VALUES (?,?,?,?,?,?,?,?)",
            (req.source_text, req.source_lang, req.target_lang, req.model_output, req.confidence_score,
             translator.mode, req.suggested_correction, req.comment))
        db.commit()
    return {"status": "success", "message": "Thanks - logged for future retraining."}


@app.get("/api/v1/feedback")
def list_feedback(limit: int = 20):
    with closing(sqlite3.connect(DB_PATH)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT * FROM feedback ORDER BY id DESC LIMIT ?", (max(1, min(limit, 200)),)).fetchall()
        total = db.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
    return {"total": total, "rows": [dict(r) for r in rows]}


@app.get("/api/v1/health")
def health():
    return {"status": "ok", "mode": translator.mode, "adapters": translator.adapters, "device": translator.device,
            "source_langs": list(SOURCE_LANGS), "target_langs": list(TARGET_LANGS)}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")

from __future__ import annotations
import json
import shutil
import sys
import time
import uuid
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

# Add project root to sys.path
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from src.demo.inference import run_inference, draw_annotations, find_funsd_doc

app = FastAPI(title="Margo AI Document Field Extraction Demo")

STATIC_DIR = project_root / "src/demo/static"
UPLOADS_DIR = STATIC_DIR / "uploads"
RESULTS_DIR = STATIC_DIR / "results"
EXPORTS_DIR = project_root / "exports"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

SUPPORTED_MODELS = {
    "baseline": {
        "name": "Baseline (gold OCR draft)",
        "architecture": "Gold OCR + QA linker",
        "task": "baseline",
        "description": "Р‘С‹СЃС‚СЂС‹Р№ СЌС‚Р°Р»РѕРЅРЅС‹Р№ С‡РµСЂРЅРѕРІРёРє РїРѕ РїРѕРґРіРѕС‚РѕРІР»РµРЅРЅС‹Рј OCR-Р±Р»РѕРєР°Рј FUNSD.",
        "requires_funsd": False,
        "supports_upload": True,
        "latency_class": "fast",
        "progress_steps": ["РџРѕРґРіРѕС‚РѕРІРєР° РґРѕРєСѓРјРµРЅС‚Р°", "Р—Р°РіСЂСѓР·РєР° OCR-Р±Р»РѕРєРѕРІ", "РџРѕСЃС‚СЂРѕРµРЅРёРµ QA-СЃРІСЏР·РµР№", "Р’РёР·СѓР°Р»РёР·Р°С†РёСЏ"],
        "artifacts": [],
    },
    "yolo_doc_fields_macos": {
        "name": "YOLO Layout Detector",
        "architecture": "YOLO",
        "task": "layout_object_detection",
        "description": "Р”РµС‚РµРєС‚РёСЂСѓРµС‚ РїРѕР»СЏ РЅР° РїСЂРѕРёР·РІРѕР»СЊРЅРѕРј РёР·РѕР±СЂР°Р¶РµРЅРёРё; OCR-С‚РµРєСЃС‚ РґРѕСЃС‚СѓРїРµРЅ РґР»СЏ FUNSD-РѕР±СЂР°Р·С†РѕРІ.",
        "requires_funsd": False,
        "supports_upload": True,
        "latency_class": "medium",
        "progress_steps": ["РџРѕРґРіРѕС‚РѕРІРєР° РёР·РѕР±СЂР°Р¶РµРЅРёСЏ", "Р—Р°РіСЂСѓР·РєР° YOLO", "Р”РµС‚РµРєС†РёСЏ Р±Р»РѕРєРѕРІ", "РЎРІСЏР·С‹РІР°РЅРёРµ QA", "Р’РёР·СѓР°Р»РёР·Р°С†РёСЏ"],
        "artifacts": ["native/best.pt"],
    },
    "minilm_bbox_macos": {
        "name": "MiniLM + bbox classifier",
        "architecture": "MiniLM+bbox",
        "task": "entity_classification",
        "description": "РљР»Р°СЃСЃРёС„РёС†РёСЂСѓРµС‚ OCR/layout-Р±Р»РѕРєРё; РґР»СЏ РѕР±С‹С‡РЅРѕРіРѕ upload РґРµРјРѕ Р°РІС‚РѕРјР°С‚РёС‡РµСЃРєРё СЃС‚СЂРѕРёС‚ С‡РµСЂРЅРѕРІСѓСЋ layout-СЂР°Р·РјРµС‚РєСѓ.",
        "requires_funsd": False,
        "supports_upload": True,
        "latency_class": "medium",
        "progress_steps": ["Р—Р°РіСЂСѓР·РєР° OCR-Р±Р»РѕРєРѕРІ", "Р—Р°РіСЂСѓР·РєР° СЌРЅРєРѕРґРµСЂР°", "РљР»Р°СЃСЃРёС„РёРєР°С†РёСЏ Р±Р»РѕРєРѕРІ", "РЎРІСЏР·С‹РІР°РЅРёРµ QA", "Р’РёР·СѓР°Р»РёР·Р°С†РёСЏ"],
        "artifacts": ["native/best.pt", "native/tokenizer", "native/encoder"],
    },
    "deberta_v3_bbox_macos": {
        "name": "DeBERTa-v3 + bbox classifier",
        "architecture": "DeBERTa-v3+bbox",
        "task": "entity_classification",
        "description": "РљР»Р°СЃСЃРёС„РёРєР°С‚РѕСЂ OCR/layout-Р±Р»РѕРєРѕРІ; РґР»СЏ РѕР±С‹С‡РЅРѕРіРѕ upload РґРµРјРѕ Р°РІС‚РѕРјР°С‚РёС‡РµСЃРєРё СЃС‚СЂРѕРёС‚ С‡РµСЂРЅРѕРІСѓСЋ layout-СЂР°Р·РјРµС‚РєСѓ.",
        "requires_funsd": False,
        "supports_upload": True,
        "latency_class": "medium",
        "progress_steps": ["Р—Р°РіСЂСѓР·РєР° OCR-Р±Р»РѕРєРѕРІ", "Р—Р°РіСЂСѓР·РєР° DeBERTa", "РљР»Р°СЃСЃРёС„РёРєР°С†РёСЏ Р±Р»РѕРєРѕРІ", "РЎРІСЏР·С‹РІР°РЅРёРµ QA", "Р’РёР·СѓР°Р»РёР·Р°С†РёСЏ"],
        "artifacts": ["native/best.pt", "native/tokenizer", "native/encoder"],
    },
    "graph_sage_macos": {
        "name": "GraphSAGE",
        "architecture": "GraphSAGE",
        "task": "entity_classification",
        "description": "РСЃРїРѕР»СЊР·СѓРµС‚ РіСЂР°С„ СЃРѕСЃРµРґРЅРёС… Р±Р»РѕРєРѕРІ; РґР»СЏ РѕР±С‹С‡РЅРѕРіРѕ upload РґРµРјРѕ Р°РІС‚РѕРјР°С‚РёС‡РµСЃРєРё СЃС‚СЂРѕРёС‚ С‡РµСЂРЅРѕРІСѓСЋ layout-СЂР°Р·РјРµС‚РєСѓ.",
        "requires_funsd": False,
        "supports_upload": True,
        "latency_class": "fast",
        "progress_steps": ["Р—Р°РіСЂСѓР·РєР° OCR-РіСЂР°С„Р°", "Р—Р°РіСЂСѓР·РєР° GraphSAGE", "РљР»Р°СЃСЃРёС„РёРєР°С†РёСЏ СѓР·Р»РѕРІ", "РЎРІСЏР·С‹РІР°РЅРёРµ QA", "Р’РёР·СѓР°Р»РёР·Р°С†РёСЏ"],
        "artifacts": ["native/best.pt"],
    },
    "layoutlmv3_base_macos": {
        "name": "LayoutLMv3",
        "architecture": "LayoutLMv3",
        "task": "multimodal_token_classification",
        "description": "РњСѓР»СЊС‚РёРјРѕРґР°Р»СЊРЅР°СЏ РјРѕРґРµР»СЊ РїРѕ РёР·РѕР±СЂР°Р¶РµРЅРёСЋ Рё OCR/layout-Р±Р»РѕРєР°Рј; upload РїРѕРґРґРµСЂР¶РёРІР°РµС‚СЃСЏ С‡РµСЂРµР· fallback-СЂР°Р·РјРµС‚РєСѓ.",
        "requires_funsd": False,
        "supports_upload": True,
        "latency_class": "slow",
        "progress_steps": ["Р—Р°РіСЂСѓР·РєР° РёР·РѕР±СЂР°Р¶РµРЅРёСЏ Рё OCR", "Р—Р°РіСЂСѓР·РєР° LayoutLMv3", "Token classification", "РђРіСЂРµРіР°С†РёСЏ Р±Р»РѕРєРѕРІ", "Р’РёР·СѓР°Р»РёР·Р°С†РёСЏ"],
        "artifacts": ["native/best_hf/config.json", "native/best_hf/model.safetensors"],
    },
    "gemma3_4b_vlm_lora_macos": {
        "name": "Gemma 3 4B VLM LoRA",
        "architecture": "Gemma VLM LoRA",
        "task": "image+ocr_to_json",
        "description": "РўСЏР¶РµР»Р°СЏ VLM-РјРѕРґРµР»СЊ; РґР»СЏ upload РїРѕР»СѓС‡Р°РµС‚ Р°РІС‚РѕРјР°С‚РёС‡РµСЃРєРё РїРѕРґРіРѕС‚РѕРІР»РµРЅРЅС‹Р№ layout-РєРѕРЅС‚РµРєСЃС‚.",
        "requires_funsd": False,
        "supports_upload": True,
        "latency_class": "slow",
        "progress_steps": ["Р—Р°РіСЂСѓР·РєР° РёР·РѕР±СЂР°Р¶РµРЅРёСЏ Рё OCR", "Р—Р°РіСЂСѓР·РєР° LoRA adapter", "Р“РµРЅРµСЂР°С†РёСЏ JSON", "РџСЂРѕРІРµСЂРєР° РѕС‚РІРµС‚Р°", "Р’РёР·СѓР°Р»РёР·Р°С†РёСЏ"],
        "artifacts": ["native/adapter/adapter_config.json", "native/adapter/adapter_model.safetensors"],
    },
}


def _model_status(model_id: str, spec: dict) -> tuple[str, str | None]:
    if model_id == "baseline":
        return "ready", None

    model_dir = EXPORTS_DIR / model_id
    manifest_path = model_dir / "manifest.json"
    if not manifest_path.exists():
        return "missing", "РќРµ РЅР°Р№РґРµРЅ manifest.json"

    missing = [rel for rel in spec["artifacts"] if not (model_dir / rel).exists()]
    if missing:
        return "missing", "РќРµ РЅР°Р№РґРµРЅС‹ Р°СЂС‚РµС„Р°РєС‚С‹: " + ", ".join(missing)

    return "ready", None


def _read_manifest(model_id: str) -> dict:
    manifest_path = EXPORTS_DIR / model_id / "manifest.json"
    if not manifest_path.exists():
        return {}
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _model_payload(model_id: str, spec: dict) -> dict:
    manifest = _read_manifest(model_id)
    status, status_message = _model_status(model_id, spec)
    return {
        "id": model_id,
        "name": spec["name"],
        "architecture": manifest.get("architecture", spec["architecture"]),
        "task": manifest.get("task", spec["task"]),
        "description": spec["description"],
        "requires_funsd": spec["requires_funsd"],
        "supports_upload": spec["supports_upload"],
        "latency_class": spec["latency_class"],
        "progress_steps": spec["progress_steps"],
        "status": status,
        "status_message": status_message,
        "disabled": status != "ready",
    }


def _get_model_or_404(model_id: str) -> dict:
    spec = SUPPORTED_MODELS.get(model_id)
    if not spec:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' is not supported by the demo.")

    status, status_message = _model_status(model_id, spec)
    if status != "ready":
        raise HTTPException(status_code=409, detail=status_message or f"Model '{model_id}' is not ready.")

    return spec


def _assert_image(path: Path) -> None:
    try:
        with Image.open(path) as img:
            img.verify()
    except Exception as exc:
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.") from exc


@app.get("/", response_class=HTMLResponse)
def read_root():
    return _read_static_html("index.html")


def _read_static_html(filename: str) -> HTMLResponse:
    html_path = STATIC_DIR / filename
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
    return HTMLResponse(content=f"<h1>{filename} not found in src/demo/static</h1>", status_code=404)












@app.get("/api/models")
def get_models():
    """List supported demo models with UI capabilities and artifact status."""
    return [_model_payload(model_id, spec) for model_id, spec in SUPPORTED_MODELS.items()]


@app.get("/api/samples")
def get_samples():
    """List sample FUNSD documents from the test set."""
    samples = []
    test_docs_dir = project_root / "data/processed/documents/test"
    if test_docs_dir.exists():
        for p in sorted(test_docs_dir.glob("*.json"))[:15]:
            doc_data = find_funsd_doc(p.stem) or {}
            samples.append({
                "id": p.stem,
                "name": f"Document {p.stem}",
                "entities": len(doc_data.get("entities", [])),
                "relations": len(doc_data.get("relations", [])),
            })
    return samples


@app.post("/api/predict")
async def predict(
    model: str = Form(...),
    file: UploadFile | None = File(None),
    sample_id: str | None = Form(None),
):
    """Run document layout detection and relation extraction."""
    t0 = time.perf_counter()
    spec = _get_model_or_404(model)
    request_id = uuid.uuid4().hex[:10]

    image_path = None
    source_name = None
    if file and file.filename:
        safe_filename = Path(file.filename).name
        suffix = Path(safe_filename).suffix.lower()
        if suffix not in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}:
            raise HTTPException(status_code=400, detail="Please upload an image file.")

        target_path = UPLOADS_DIR / f"{Path(safe_filename).stem}_{request_id}{suffix}"
        with target_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        _assert_image(target_path)
        image_path = target_path
        source_name = safe_filename
    elif sample_id:
        doc_data = find_funsd_doc(sample_id)
        if doc_data and "image_path" in doc_data:
            src_img_path = project_root / doc_data["image_path"]
            if src_img_path.exists():
                target_path = UPLOADS_DIR / f"{src_img_path.stem}_{request_id}{src_img_path.suffix}"
                shutil.copy2(src_img_path, target_path)
                image_path = target_path
                source_name = src_img_path.name

    if not image_path or not image_path.exists():
        raise HTTPException(status_code=400, detail="No valid input image provided.")

    try:
        result = run_inference(model, image_path, source_name=source_name)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

    visualized_filename = f"vis_{model}_{request_id}_{image_path.stem}.png"
    visualized_path = RESULTS_DIR / visualized_filename
    draw_annotations(image_path, result, visualized_path)

    result["original_image_url"] = f"/static/uploads/{image_path.name}"
    result["visualized_image_url"] = f"/static/results/{visualized_filename}"
    result["request_id"] = request_id
    result["selected_model"] = _model_payload(model, spec)
    result.setdefault("stats", {})
    result["stats"]["total_time_ms"] = (time.perf_counter() - t0) * 1000

    return result


if __name__ == "__main__":
    import uvicorn
    print("Starting FastAPI app on http://127.0.0.1:8000")
    uvicorn.run("src.demo.app:app", host="127.0.0.1", port=8000, reload=True)

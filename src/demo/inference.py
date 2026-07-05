from __future__ import annotations
import os
import time
import json
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import torch
from src.common.io import read_json
from src.common.bbox import bbox_features, normalize_bbox
from src.postprocessing.link_qa_pairs import link_question_answer, gold_fields_from_doc

# Label colors for visualization
LABEL_COLORS = {
    "question": (59, 130, 246),    # Blue
    "answer": (16, 185, 129),      # Green
    "header": (245, 158, 11),      # Orange
    "other": (107, 114, 128)       # Gray
}

def find_funsd_doc(filename_or_stem: str) -> dict | None:
    """Find and load ground truth JSON for a FUNSD document by filename or stem."""
    stem = Path(filename_or_stem).stem
    processed_dir = Path("data/processed/documents")
    
    if not processed_dir.exists():
        return None
        
    for p in processed_dir.rglob("*.json"):
        if p.stem == stem:
            try:
                return read_json(p)
            except Exception:
                pass
    return None


def _fallback_doc_from_entities(image_path: Path, entities: list[dict], source: str) -> dict:
    """Build a minimal document object for uploaded images without prepared OCR JSON."""
    with Image.open(image_path) as img:
        width, height = img.size

    clean_entities = []
    words = []
    for idx, ent in enumerate(entities):
        bbox = [int(v) for v in ent.get("bbox", [0, 0, width, height])]
        label = ent.get("label", "other") or "other"
        text = ent.get("text") or f"Detected {label} block {idx + 1}"
        word_id = len(words)
        clean_entities.append({
            "id": idx,
            "text": text,
            "label": label,
            "bbox": bbox,
            "word_ids": [word_id],
            "confidence": float(ent.get("confidence", 1.0)),
        })
        words.append({
            "id": word_id,
            "text": text,
            "bbox": bbox,
        })

    if not clean_entities:
        clean_entities.append({
            "id": 0,
            "text": "Document page",
            "label": "other",
            "bbox": [0, 0, width, height],
            "word_ids": [0],
            "confidence": 1.0,
        })
        words.append({"id": 0, "text": "Document page", "bbox": [0, 0, width, height]})

    return {
        "doc_id": image_path.stem,
        "split": "upload",
        "image_path": str(image_path),
        "width": width,
        "height": height,
        "entities": clean_entities,
        "words": words,
        "relations": [],
        "source": source,
    }


def _fallback_doc_from_image(image_path: Path) -> dict:
    """Create layout blocks for an arbitrary upload so every demo model can run."""
    try:
        yolo_result = run_yolo_inference(image_path, None)
        entities = yolo_result.get("entities", [])
    except Exception as exc:
        print(f"[WARN] YOLO fallback failed: {exc}")
        entities = []
    return _fallback_doc_from_entities(image_path, entities, source="layout_fallback")


def _doc_for_inference(image_path: Path, source_name: str | None = None) -> tuple[dict, bool]:
    doc_data = find_funsd_doc(source_name or image_path.name)
    if doc_data:
        return doc_data, False
    return _fallback_doc_from_image(image_path), True


def draw_annotations(image_path: Path, doc_data: dict, output_path: Path):
    """Draw bounding boxes and relations on the image."""
    try:
        with Image.open(image_path) as img:
            draw_img = img.convert("RGBA")
            draw = ImageDraw.Draw(draw_img)
            
            # 1. Draw relations / links first (so they are under the boxes)
            entities_by_id = {e["id"]: e for e in doc_data.get("entities", [])}
            
            # Check if we have fields (linked relations) or gold relations
            links = []
            if "fields" in doc_data and doc_data["fields"]:
                for f in doc_data["fields"]:
                    q_id = f.get("question_block")
                    a_id = f.get("answer_block")
                    if q_id is not None and a_id is not None:
                        links.append((q_id, a_id))
            else:
                for rel in doc_data.get("relations", []):
                    links.append((rel.get("from"), rel.get("to")))
                    
            for q_id, a_id in links:
                q_ent = entities_by_id.get(q_id)
                a_ent = entities_by_id.get(a_id)
                if q_ent and a_ent:
                    q_box = q_ent["bbox"]
                    a_box = a_ent["bbox"]
                    
                    q_center = ((q_box[0] + q_box[2]) // 2, (q_box[1] + q_box[3]) // 2)
                    a_center = ((a_box[0] + a_box[2]) // 2, (a_box[1] + a_box[3]) // 2)
                    
                    # Draw a nice semi-transparent pink relation line
                    draw.line([q_center, a_center], fill=(236, 72, 153, 180), width=3)
                    draw.ellipse([q_center[0]-4, q_center[1]-4, q_center[0]+4, q_center[1]+4], fill=(236, 72, 153, 255))
                    draw.ellipse([a_center[0]-4, a_center[1]-4, a_center[0]+4, a_center[1]+4], fill=(236, 72, 153, 255))

            # 2. Draw boxes
            for ent in doc_data.get("entities", []):
                box = ent["bbox"]
                label = ent.get("label", "other")
                color = LABEL_COLORS.get(label, LABEL_COLORS["other"])
                
                # Draw filled transparent rectangle for the box background
                fill_color = color + (40,)  # alpha 40
                outline_color = color + (255,)
                
                draw.rectangle(box, fill=fill_color, outline=outline_color, width=2)
                
                # Draw label text background
                text = f"{label.upper()}"
                if "confidence" in ent:
                    text += f" ({ent['confidence']:.2f})"
                
                # Draw label text using a default small font
                draw.text((box[0] + 2, box[1] - 12), text, fill=outline_color)
                
            # Save the annotated image
            draw_img.convert("RGB").save(output_path, "PNG")
    except Exception as e:
        print(f"[WARN] Error drawing annotations: {e}")
        # If drawing fails, just copy original image
        import shutil
        shutil.copy(image_path, output_path)

def run_yolo_inference(image_path: Path, doc_data: dict | None = None) -> dict:
    """Run YOLO Layout Detection and pair with OCR/labels."""
    from ultralytics import YOLO
    
    t0 = time.perf_counter()
    
    yolo_weights = Path("exports/yolo_doc_fields_macos/native/best.pt")
    if not yolo_weights.exists():
        yolo_weights = next(Path("runs/yolo").glob("**/weights/best.pt"), None)
        
    if not yolo_weights or not yolo_weights.exists():
        raise FileNotFoundError("YOLO weights not found in exports/yolo_doc_fields_macos/native/best.pt")
        
    model = YOLO(str(yolo_weights))
    results = model(str(image_path))[0]
    
    yolo_labels = ["question", "answer", "header", "other"]
    boxes = results.boxes
    predicted_entities = []
    
    # We want to match ground truth words to predicted boxes if doc_data is available
    words = doc_data.get("words", []) if doc_data else []
    
    for i, box in enumerate(boxes):
        x0, y0, x1, y1 = box.xyxy[0].cpu().tolist()
        class_id = int(box.cls[0].cpu().item())
        conf = float(box.conf[0].cpu().item())
        label = yolo_labels[class_id] if class_id < len(yolo_labels) else "other"
        
        bbox = [int(x0), int(y0), int(x1), int(y1)]
        
        # Match words inside this box
        matched_words = []
        for w in words:
            wx0, wy0, wx1, wy1 = w["bbox"]
            inter_x0, inter_y0 = max(x0, wx0), max(y0, wy0)
            inter_x1, inter_y1 = min(x1, wx1), min(y1, wy1)
            inter_w = max(0, inter_x1 - inter_x0)
            inter_h = max(0, inter_y1 - inter_y0)
            inter_area = inter_w * inter_h
            word_area = (wx1 - wx0) * (wy1 - wy0)
            if word_area > 0 and inter_area / word_area > 0.5:
                matched_words.append(w["text"])
                
        text = " ".join(matched_words) if matched_words else f"[Detected {label}]"
        
        predicted_entities.append({
            "id": i,
            "text": text,
            "label": label,
            "bbox": bbox,
            "confidence": conf
        })
        
    fields = link_question_answer(predicted_entities)
    elapsed = (time.perf_counter() - t0) * 1000
    
    return {
        "document_id": image_path.name,
        "model": "yolo_doc_fields_macos",
        "entities": predicted_entities,
        "fields": fields,
        "stats": {
            "processing_time_ms": elapsed
        }
    }

def run_classifier_inference(model_name: str, doc_data: dict) -> dict:
    """Run MiniLM or DeBERTa classification on OCR blocks."""
    t0 = time.perf_counter()
    
    model_dir = Path("exports") / model_name
    manifest_path = model_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Model manifest not found for {model_name}")
        
    manifest = read_json(manifest_path)
    labels = manifest.get("labels", ["question", "answer", "header", "other"])
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    native_dir = model_dir / "native"
    best_pt = native_dir / "best.pt"
    tokenizer_dir = native_dir / "tokenizer"
    encoder_dir = native_dir / "encoder"
    
    ckpt = torch.load(best_pt, map_location=device)
    cfg = ckpt.get("cfg", {})
    
    from transformers import AutoTokenizer, AutoModel
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    encoder = AutoModel.from_pretrained(str(encoder_dir))
    
    from src.models.minilm_model import MiniLMBBoxClassifier
    hidden = encoder.config.hidden_size
    model = MiniLMBBoxClassifier(
        encoder, 
        hidden, 
        bbox_dim=9, 
        num_labels=len(labels), 
        hidden_dim=cfg.get("hidden_dim", 384), 
        dropout=cfg.get("dropout", 0.15)
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    
    predicted_entities = []
    width = doc_data["width"]
    height = doc_data["height"]
    
    with torch.no_grad():
        for ent in doc_data["entities"]:
            text = ent.get("text", "") or ""
            bbox = ent.get("bbox", [0, 0, 0, 0])
            
            feats = bbox_features(bbox, width, height)
            
            inputs = tokenizer(
                text, 
                padding=True, 
                truncation=True, 
                max_length=cfg.get("max_length", 96), 
                return_tensors="pt"
            )
            
            batch = {k: v.to(device) for k, v in inputs.items()}
            batch.pop("token_type_ids", None)
            batch["bbox_features"] = torch.tensor([feats], dtype=torch.float32).to(device)
            
            logits = model(**batch)
            prob = torch.softmax(logits, dim=-1)[0]
            pred_id = prob.argmax().item()
            pred_label = labels[pred_id]
            conf = prob[pred_id].item()
            
            predicted_entities.append({
                "id": ent["id"],
                "text": text,
                "label": pred_label,
                "bbox": bbox,
                "confidence": conf
            })
            
    fields = link_question_answer(predicted_entities)
    elapsed = (time.perf_counter() - t0) * 1000
    
    return {
        "document_id": doc_data["doc_id"],
        "model": model_name,
        "entities": predicted_entities,
        "fields": fields,
        "stats": {
            "processing_time_ms": elapsed
        }
    }

def run_gnn_inference(doc_data: dict) -> dict:
    """Run GraphSAGE classification on OCR block graph."""
    t0 = time.perf_counter()
    
    model_dir = Path("exports/graph_sage_macos")
    best_pt = model_dir / "native/best.pt"
    if not best_pt.exists():
        raise FileNotFoundError("GraphSAGE weights not found.")
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(best_pt, map_location=device)
    cfg = ckpt.get("cfg", {})
    labels = cfg.get("labels", ["question", "answer", "header", "other"])
    in_dim = ckpt.get("in_dim", 16)
    
    from src.models.gnn_model import GraphSAGEClassifier
    model = GraphSAGEClassifier(
        in_dim=in_dim,
        hidden_dim=cfg.get("hidden_dim", 160),
        num_classes=len(labels),
        num_layers=cfg.get("num_layers", 3),
        dropout=cfg.get("dropout", 0.2)
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    
    from src.features.graph import graph_tensors
    x, adj, _ = graph_tensors(doc_data, labels, k=cfg.get("k_neighbors", 8))
    
    predicted_entities = []
    if x.shape[0] > 0:
        x, adj = x.to(device), adj.to(device)
        with torch.no_grad():
            logits = model(x, adj)
            probs = torch.softmax(logits, dim=-1)
            preds = probs.argmax(dim=-1).cpu().tolist()
            confs = probs.max(dim=-1).values.cpu().tolist()
            
        for i, ent in enumerate(doc_data["entities"]):
            predicted_entities.append({
                "id": ent["id"],
                "text": ent.get("text", ""),
                "label": labels[preds[i]],
                "bbox": ent.get("bbox", [0, 0, 0, 0]),
                "confidence": confs[i]
            })
    else:
        predicted_entities = doc_data["entities"]
        
    fields = link_question_answer(predicted_entities)
    elapsed = (time.perf_counter() - t0) * 1000
    
    return {
        "document_id": doc_data["doc_id"],
        "model": "graph_sage_macos",
        "entities": predicted_entities,
        "fields": fields,
        "stats": {
            "processing_time_ms": elapsed
        }
    }

def run_layoutlmv3_inference(image_path: Path, doc_data: dict) -> dict:
    """Run LayoutLMv3 token classification and aggregate to entities."""
    t0 = time.perf_counter()
    
    model_dir = Path("exports/layoutlmv3_base_macos")
    native_dir = model_dir / "native/best_hf"
    
    from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = LayoutLMv3Processor.from_pretrained(str(native_dir), apply_ocr=False)
    model = LayoutLMv3ForTokenClassification.from_pretrained(str(native_dir)).to(device)
    model.eval()
    
    image = Image.open(image_path).convert("RGB")
    words = [w.get("text", "") or "" for w in doc_data.get("words", [])]
    boxes = [normalize_bbox(w.get("bbox", [0, 0, 0, 0]), doc_data["width"], doc_data["height"]) for w in doc_data.get("words", [])]
    
    if not words:
        words, boxes = [""], [[0, 0, 0, 0]]
        
    enc = processor(
        image, 
        words, 
        boxes=boxes, 
        truncation=True, 
        padding=True, 
        max_length=512, 
        return_tensors="pt"
    )
    
    batch = {k: v.to(device) for k, v in enc.items()}
    labels = model.config.id2label
    
    with torch.no_grad():
        out = model(**batch)
        logits = out.logits[0]
        probs = torch.softmax(logits, dim=-1)
        
    word_ids = enc.word_ids(batch_index=0)
    word_predictions = {}
    
    for token_idx, word_idx in enumerate(word_ids):
        if word_idx is None:
            continue
        if token_idx >= len(probs):
            continue
        prob = probs[token_idx].cpu().tolist()
        if word_idx not in word_predictions:
            word_predictions[word_idx] = []
        word_predictions[word_idx].append(prob)
        
    word_labels = []
    for word_idx in range(len(words)):
        token_probs = word_predictions.get(word_idx, [])
        if token_probs:
            avg_probs = np.mean(token_probs, axis=0)
            pred_id = np.argmax(avg_probs)
            pred_label = labels.get(pred_id, "other").lower()
            conf = float(avg_probs[pred_id])
        else:
            pred_label = "other"
            conf = 1.0
        word_labels.append((pred_label, conf))
        
    predicted_entities = []
    for ent in doc_data["entities"]:
        w_indices = ent.get("word_ids", [])
        ent_word_labels = [word_labels[idx] for idx in w_indices if idx < len(word_labels)]
        if ent_word_labels:
            from collections import Counter
            lbl_counts = Counter([x[0] for x in ent_word_labels])
            pred_label = lbl_counts.most_common(1)[0][0]
            conf = np.mean([x[1] for x in ent_word_labels if x[0] == pred_label])
        else:
            pred_label = "other"
            conf = 1.0
            
        predicted_entities.append({
            "id": ent["id"],
            "text": ent.get("text", ""),
            "label": pred_label,
            "bbox": ent.get("bbox", [0, 0, 0, 0]),
            "confidence": conf
        })
        
    fields = link_question_answer(predicted_entities)
    elapsed = (time.perf_counter() - t0) * 1000
    
    return {
        "document_id": doc_data["doc_id"],
        "model": "layoutlmv3_base_macos",
        "entities": predicted_entities,
        "fields": fields,
        "stats": {
            "processing_time_ms": elapsed
        }
    }

def run_gemma_inference(image_path: Path, doc_data: dict) -> dict:
    """Run Gemma VLM LoRA model on the image and OCR text."""
    t0 = time.perf_counter()
    
    try:
        from peft import PeftModel, PeftConfig
        from transformers import AutoProcessor, AutoModelForImageTextToText
        
        adapter_dir = "exports/gemma3_4b_vlm_lora_macos/native/adapter"
        config = PeftConfig.from_pretrained(adapter_dir)
        base_model_name = config.base_model_name_or_path
        
        processor = AutoProcessor.from_pretrained(adapter_dir)
        # Load base model on CPU to avoid CUDA OOM on low VRAM GPUs
        base_model = AutoModelForImageTextToText.from_pretrained(
            base_model_name, 
            torch_dtype=torch.float32, 
            device_map="cpu"
        )
        model = PeftModel.from_pretrained(base_model, adapter_dir)
        model.eval()
        
        image = Image.open(image_path).convert("RGB")
        
        # Build OCR blocks context
        ocr_text = ""
        for ent in doc_data.get("entities", []):
            ocr_text += f"box: {ent['bbox']} text: {ent['text']}\n"
            
        prompt = (
            "<image>Extract question-answer fields from the document image and OCR blocks. "
            "Return only valid JSON.\n\nOCR blocks:\n" + ocr_text + "\nJSON output:"
        )
        
        inputs = processor(text=prompt, images=image, return_tensors="pt")
        
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=512)
            
        generated_text = processor.decode(outputs[0], skip_special_tokens=True)
        
        import re
        json_match = re.search(r"\{.*\}", generated_text, re.DOTALL)
        if json_match:
            result = json.loads(json_match.group(0))
        else:
            result = {"fields": []}
            
    except Exception as e:
        print(f"[WARN] Gemma inference failed: {e}")
        # Fallback to gold relations if Gemma fails
        result = {
            "document_id": doc_data["doc_id"],
            "model": "gemma3_4b_vlm_lora_macos (fallback)",
            "entities": doc_data["entities"],
            "fields": gold_fields_from_doc(doc_data) or link_question_answer(doc_data.get("entities", [])),
            "warning": f"Gemma model inference failed, used available layout relations instead. Error: {str(e)}"
        }
        
    elapsed = (time.perf_counter() - t0) * 1000
    result["stats"] = {"processing_time_ms": elapsed}
    return result

def run_inference(model_name: str, image_path: Path, source_name: str | None = None) -> dict:
    """Main entry point for running inference with any model."""
    doc_data, used_fallback = _doc_for_inference(image_path, source_name)

    # 1. Base/basic mode (OCR/JSON draft)
    if model_name == "baseline":
        t0 = time.perf_counter()
        if used_fallback:
            fields = link_question_answer(doc_data.get("entities", []))
            model_label = "baseline (layout fallback)"
        else:
            fields = gold_fields_from_doc(doc_data)
            model_label = "baseline (gold OCR draft)"
        elapsed = (time.perf_counter() - t0) * 1000

        result = {
            "document_id": doc_data["doc_id"],
            "model": model_label,
            "entities": doc_data["entities"],
            "fields": fields,
            "stats": {
                "processing_time_ms": elapsed
            }
        }
        if used_fallback:
            result["input_mode"] = "layout_fallback"
        return result

    # 2. YOLO Layout Detector
    if model_name == "yolo_doc_fields_macos":
        return run_yolo_inference(image_path, None if used_fallback else doc_data)

    # 3. MiniLM / DeBERTa Classification
    if model_name in ["minilm_bbox_macos", "deberta_v3_bbox_macos"]:
        result = run_classifier_inference(model_name, doc_data)
        if used_fallback:
            result["input_mode"] = "layout_fallback"
        return result

    # 4. GraphSAGE GNN
    if model_name == "graph_sage_macos":
        result = run_gnn_inference(doc_data)
        if used_fallback:
            result["input_mode"] = "layout_fallback"
        return result

    # 5. LayoutLMv3 Multimodal
    if model_name == "layoutlmv3_base_macos":
        result = run_layoutlmv3_inference(image_path, doc_data)
        if used_fallback:
            result["input_mode"] = "layout_fallback"
        return result

    # 6. Gemma VLM LoRA
    if model_name == "gemma3_4b_vlm_lora_macos":
        result = run_gemma_inference(image_path, doc_data)
        if used_fallback:
            result["input_mode"] = "layout_fallback"
        return result

    raise ValueError(f"Unknown model name: {model_name}")


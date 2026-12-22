from pathlib import Path
from io import BytesIO
from datetime import datetime, timezone
import base64
import gc
import sqlite3
import threading

import numpy as np
import torch
import torch.nn as nn

from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse


# ============================================================
# RADIASENSE - FASTAPI BACKEND
# Version: 1.5.0
# Experimental chest X-ray research prototype
# ============================================================

# Keep CPU and thread memory overhead low on small hosting instances.
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

APP_VERSION = "1.5.0"

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "radiasense_xray_resnet18_improved.pth"
DATABASE_PATH = ROOT / "backend" / "radiasense.db"
REPORTS_DIR = ROOT / "reports"
HEATMAP_DIR = REPORTS_DIR / "heatmaps"

DEVICE = torch.device("cpu")
MAX_UPLOAD_SIZE = 12 * 1024 * 1024
MODEL_NAME = "ResNet18 Fine-Tuned"

DISCLAIMER = (
    "Experimental research tool. Not for clinical diagnosis. "
    "Do not use this result for treatment or medical decisions."
)

# Global model state. The model is loaded only when the first prediction
# is requested, so the web service can bind its port and answer health checks.
model = None
classes = []
IMAGE_SIZE = 192
preprocess = None
model_loaded = False
model_error = None
model_lock = threading.Lock()


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="RadiaSense API",
    description="Explainable Chest X-ray Research Assistant",
    version=APP_VERSION
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ============================================================
# DATABASE
# ============================================================

def get_connection():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(DATABASE_PATH), timeout=20)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    HEATMAP_DIR.mkdir(parents=True, exist_ok=True)

    connection = get_connection()
    try:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                normal_probability REAL NOT NULL,
                pneumonia_probability REAL NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        connection.commit()
    finally:
        connection.close()


# ============================================================
# MODEL LOADING
# ============================================================

def load_model():
    """
    Load the trained ResNet18 model on demand.

    mmap=True avoids eagerly copying the complete checkpoint into RAM.
    assign=True assigns checkpoint tensors to the model rather than
    copying them into a second set of parameter tensors.

    The checkpoint is trusted local project data. weights_only=True
    restricts deserialization to supported weights-only objects.
    """
    global model, classes, IMAGE_SIZE
    global preprocess, model_loaded, model_error

    if model_loaded and model is not None:
        return True

    # Prevent two simultaneous first requests from loading two models.
    with model_lock:
        if model_loaded and model is not None:
            return True

        if not MODEL_PATH.exists():
            model_error = f"Model file not found: {MODEL_PATH}"
            print(model_error)
            return False

        checkpoint = None
        new_model = None

        try:
            print("Loading RadiaSense model (memory-mapped, CPU)...")

            checkpoint = torch.load(
                MODEL_PATH,
                map_location="cpu",
                weights_only=True,
                mmap=True
            )

            loaded_classes = checkpoint["classes"]
            loaded_image_size = int(checkpoint.get("image_size", 192))

            new_model = models.resnet18(weights=None)
            new_model.fc = nn.Linear(
                new_model.fc.in_features,
                len(loaded_classes)
            )

            new_model.load_state_dict(
                checkpoint["model_state_dict"],
                assign=True
            )
            new_model.eval()

            new_preprocess = transforms.Compose([
                transforms.Resize(
                    (loaded_image_size, loaded_image_size)
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

            # Publish model state only after all initialization succeeds.
            model = new_model
            classes = list(loaded_classes)
            IMAGE_SIZE = loaded_image_size
            preprocess = new_preprocess
            model_loaded = True
            model_error = None

            print("RadiaSense model loaded successfully.")
            print("Classes:", classes)
            print("Image size:", IMAGE_SIZE)
            return True

        except Exception as error:
            model_error = str(error)
            model_loaded = False
            model = None
            print("Model loading failed:", model_error)
            return False

        finally:
            # Model parameters assigned from mmap retain their own storage
            # references. Releasing this dictionary removes other references.
            if checkpoint is not None:
                del checkpoint
            gc.collect()


@app.on_event("startup")
def startup_event():
    # Do not load PyTorch weights during startup. This lets Render bind the
    # HTTP port and pass health checks before the first AI prediction.
    initialize_database()
    print("RadiaSense API startup complete; model will load on first prediction.")


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def prepare_image(image):
    if preprocess is None:
        raise RuntimeError("Image preprocessing is not initialized.")
    image = image.convert("RGB")
    return preprocess(image).unsqueeze(0).to(DEVICE)


def get_probabilities(image_tensor):
    with torch.inference_mode():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
    return probabilities[0].cpu().numpy()


def get_named_probabilities(probability_values):
    return {
        class_name: float(probability_values[index])
        for index, class_name in enumerate(classes)
    }


def get_normal_probability(named_probabilities):
    return float(named_probabilities.get("NORMAL", 0.0))


def get_pneumonia_probability(named_probabilities):
    return float(named_probabilities.get("PNEUMONIA", 0.0))


def save_prediction(
    filename,
    prediction,
    confidence,
    normal_probability,
    pneumonia_probability
):
    connection = get_connection()
    try:
        created_at = datetime.now(timezone.utc).isoformat()
        cursor = connection.execute(
            """
            INSERT INTO prediction_history (
                filename, prediction, confidence,
                normal_probability, pneumonia_probability, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                filename,
                prediction,
                confidence,
                normal_probability,
                pneumonia_probability,
                created_at
            )
        )
        history_id = cursor.lastrowid
        connection.commit()
        return history_id, created_at
    finally:
        connection.close()


# ============================================================
# GRAD-CAM
# ============================================================

def generate_gradcam(image_tensor, original_image, target_index):
    """
    Generate an experimental Grad-CAM visualization.
    It is not a clinical explanation or proof of disease.
    """
    cam = None
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
        from pytorch_grad_cam.utils.image import show_cam_on_image

        target_layers = [model.layer4[-1]]
        cam = GradCAM(model=model, target_layers=target_layers)

        targets = [ClassifierOutputTarget(int(target_index))]
        grayscale_cam = cam(input_tensor=image_tensor, targets=targets)[0]

        original_image = original_image.convert("RGB").resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        )
        image_array = np.asarray(original_image, dtype=np.float32) / 255.0

        visualization = show_cam_on_image(
            image_array,
            grayscale_cam,
            use_rgb=True
        )

        output = BytesIO()
        Image.fromarray(visualization).save(output, format="PNG")
        return output.getvalue()

    except Exception as error:
        print("Grad-CAM generation failed:", error)
        return None

    finally:
        if cam is not None:
            del cam
        gc.collect()


# ============================================================
# ROOT AND HEALTH ENDPOINTS
# ============================================================

@app.get("/")
def root():
    return {
        "application": "RadiaSense",
        "description": "Explainable Diagnostic Imaging Assistant",
        "version": APP_VERSION,
        "status": "online",
        "model_loaded": model_loaded,
        "disclaimer": DISCLAIMER
    }


@app.get("/health")
def health():
    return {
        "status": "online",
        "application": "RadiaSense",
        "version": APP_VERSION,
        "model_loaded": model_loaded,
        "device": str(DEVICE)
    }


# ============================================================
# MODEL INFORMATION
# ============================================================

@app.get("/model/info")
def model_info():
    return {
        "success": model_loaded,
        "model_name": MODEL_NAME,
        "architecture": "ResNet18",
        "classes": classes if model_loaded else ["NORMAL", "PNEUMONIA"],
        "image_size": IMAGE_SIZE,
        "device": str(DEVICE),
        "model_loaded": model_loaded,
        "gradcam_available": True,
        "error": model_error,
        "disclaimer": DISCLAIMER
    }


# ============================================================
# CHEST X-RAY PREDICTION
# ============================================================

@app.post("/predict/xray")
async def predict_xray(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Please upload an X-ray image.")

    allowed_types = {"image/jpeg", "image/jpg", "image/png"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Only JPG and PNG images are supported."
        )

    # Read at most limit + 1 bytes so oversized uploads are rejected
    # without loading an arbitrarily large file into memory.
    image_bytes = await file.read(MAX_UPLOAD_SIZE + 1)
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(image_bytes) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 12 MB upload limit."
        )

    try:
        with Image.open(BytesIO(image_bytes)) as opened_image:
            opened_image.verify()
        with Image.open(BytesIO(image_bytes)) as opened_image:
            original_image = opened_image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid supported image."
        )

    if not load_model() or model is None:
        raise HTTPException(
            status_code=503,
            detail=f"AI model is currently unavailable. {model_error or ''}".strip()
        )

    image_tensor = None
    heatmap_bytes = None

    try:
        image_tensor = prepare_image(original_image)
        probability_values = get_probabilities(image_tensor)

        predicted_index = int(np.argmax(probability_values))
        prediction = classes[predicted_index]
        confidence = float(probability_values[predicted_index] * 100)

        named_probabilities = get_named_probabilities(probability_values)
        normal_probability = get_normal_probability(named_probabilities) * 100
        pneumonia_probability = get_pneumonia_probability(named_probabilities) * 100

        history_id, created_at = save_prediction(
            filename=Path(file.filename).name,
            prediction=prediction,
            confidence=confidence,
            normal_probability=normal_probability,
            pneumonia_probability=pneumonia_probability
        )

        # Grad-CAM is optional: if it fails, prediction and history remain valid.
        heatmap_bytes = generate_gradcam(
            image_tensor,
            original_image,
            predicted_index
        )

        heatmap_base64 = None
        if heatmap_bytes:
            heatmap_path = HEATMAP_DIR / f"{history_id}_gradcam.png"
            heatmap_path.write_bytes(heatmap_bytes)
            heatmap_base64 = base64.b64encode(heatmap_bytes).decode("utf-8")

        explanation = (
            "Grad-CAM highlights image regions that influenced the model's "
            "prediction. It should not be interpreted as proof of disease "
            "or a clinical explanation."
        )

        return {
            "success": True,
            "history_id": history_id,
            "scan_type": "Chest X-Ray",
            "prediction": prediction,
            "confidence": round(confidence, 2),
            "probabilities": {
                "NORMAL": round(normal_probability, 2),
                "PNEUMONIA": round(pneumonia_probability, 2)
            },
            "heatmap": heatmap_base64,
            "report_url": f"/reports/{history_id}",
            "explanation": explanation,
            "created_at": created_at,
            "disclaimer": DISCLAIMER
        }

    except HTTPException:
        raise
    except Exception as error:
        print("Prediction error:", error)
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Please try another image."
        )
    finally:
        if image_tensor is not None:
            del image_tensor
        if heatmap_bytes is not None:
            del heatmap_bytes
        del original_image
        del image_bytes
        gc.collect()


# ============================================================
# PDF REPORT
# ============================================================

@app.get("/reports/{history_id}")
def download_report(history_id: int):
    connection = get_connection()
    try:
        record = connection.execute(
            "SELECT * FROM prediction_history WHERE id = ?",
            (history_id,)
        ).fetchone()
    finally:
        connection.close()

    if record is None:
        raise HTTPException(status_code=404, detail="Prediction report not found.")

    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import (
            SimpleDocTemplate,
            Paragraph,
            Spacer,
            Table,
            TableStyle,
            Image as ReportImage
        )

        pdf_buffer = BytesIO()
        document = SimpleDocTemplate(
            pdf_buffer,
            pagesize=A4,
            rightMargin=40,
            leftMargin=40,
            topMargin=40,
            bottomMargin=40
        )
        styles = getSampleStyleSheet()
        story = [
            Paragraph("RadiaSense - X-Ray Analysis Report", styles["Title"]),
            Spacer(1, 18),
            Paragraph("Experimental Chest X-Ray Research Report", styles["Heading2"]),
            Spacer(1, 12)
        ]

        details = [
            ["Report ID", str(record["id"])],
            ["Image Filename", record["filename"]],
            ["Analysis Date", record["created_at"]],
            ["Model Prediction", record["prediction"]],
            ["Model Confidence", f"{record['confidence']:.2f}%"],
            ["NORMAL Probability", f"{record['normal_probability']:.2f}%"],
            ["PNEUMONIA Probability", f"{record['pneumonia_probability']:.2f}%"]
        ]

        table = Table(details, colWidths=[170, 290])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E8F1EC")),
            ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1B3027")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("PADDING", (0, 0), (-1, -1), 8),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
        ]))

        story.extend([
            table,
            Spacer(1, 20),
            Paragraph("Grad-CAM Visualization", styles["Heading2"]),
            Spacer(1, 10)
        ])

        heatmap_path = HEATMAP_DIR / f"{history_id}_gradcam.png"
        if heatmap_path.exists():
            story.append(ReportImage(str(heatmap_path), width=300, height=300))
        else:
            story.append(Paragraph(
                "Grad-CAM visualization is unavailable for this record.",
                styles["Normal"]
            ))

        story.extend([
            Spacer(1, 18),
            Paragraph("Important Safety Disclaimer", styles["Heading2"]),
            Paragraph(DISCLAIMER, styles["Normal"]),
            Spacer(1, 10),
            Paragraph(
                "This report is generated by an experimental AI research "
                "prototype. Model predictions and visualizations are not "
                "clinically validated.",
                styles["Normal"]
            )
        ])

        document.build(story)
        pdf_buffer.seek(0)

        filename = f"RadiaSense_Report_{history_id}.pdf"
        return StreamingResponse(
            pdf_buffer,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"'
            }
        )

    except Exception as error:
        print("PDF generation failed:", error)
        raise HTTPException(
            status_code=500,
            detail="Unable to generate the PDF report."
        )


# ============================================================
# PREDICTION HISTORY
# ============================================================

@app.get("/history")
def get_history(limit: int = Query(default=50, ge=1, le=500)):
    connection = get_connection()
    try:
        records = connection.execute(
            """
            SELECT *
            FROM prediction_history
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,)
        ).fetchall()
    finally:
        connection.close()

    history = [dict(record) for record in records]
    return {
        "success": True,
        "count": len(history),
        "history": history
    }


# ============================================================
# HISTORY ANALYTICS
# ============================================================

@app.get("/history/summary")
def history_summary():
    connection = get_connection()
    try:
        total = connection.execute(
            "SELECT COUNT(*) AS total FROM prediction_history"
        ).fetchone()["total"]

        normal_count = connection.execute(
            """
            SELECT COUNT(*) AS total
            FROM prediction_history
            WHERE prediction = 'NORMAL'
            """
        ).fetchone()["total"]

        pneumonia_count = connection.execute(
            """
            SELECT COUNT(*) AS total
            FROM prediction_history
            WHERE prediction = 'PNEUMONIA'
            """
        ).fetchone()["total"]

        average_confidence = connection.execute(
            "SELECT AVG(confidence) AS average FROM prediction_history"
        ).fetchone()["average"]
    finally:
        connection.close()

    return {
        "success": True,
        "total_scans": total,
        "normal_count": normal_count,
        "pneumonia_count": pneumonia_count,
        "average_confidence": round(average_confidence or 0, 2)
    }

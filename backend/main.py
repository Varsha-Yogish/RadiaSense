
from pathlib import Path
from io import BytesIO
from datetime import datetime, timezone
import base64
import sqlite3
from xml.sax.saxutils import escape

import numpy as np
import torch
import torch.nn as nn

from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as PDFImage
)


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "radiasense_xray_resnet18_improved.pth"
DATABASE_PATH = ROOT / "backend" / "radiasense.db"

REPORTS_DIR = ROOT / "reports"
HEATMAP_DIR = REPORTS_DIR / "heatmaps"

DEVICE = torch.device("cpu")

model = None
classes = None
IMAGE_SIZE = None
preprocess = None


# --------------------------------------------------
# DATABASE
# --------------------------------------------------

def get_db_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    HEATMAP_DIR.mkdir(parents=True, exist_ok=True)

    with get_db_connection() as connection:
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


def save_prediction(filename, prediction, confidence, probabilities):
    normal_probability = probabilities.get("NORMAL", 0.0)
    pneumonia_probability = probabilities.get("PNEUMONIA", 0.0)

    created_at = datetime.now(timezone.utc).isoformat()

    with get_db_connection() as connection:
        cursor = connection.execute("""
            INSERT INTO prediction_history (
                filename,
                prediction,
                confidence,
                normal_probability,
                pneumonia_probability,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            filename,
            prediction,
            confidence,
            normal_probability,
            pneumonia_probability,
            created_at
        ))

        connection.commit()
        return cursor.lastrowid


initialize_database()


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="RadiaSense API",
    description="Experimental Explainable Medical Imaging Assistant",
    version="1.3.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# --------------------------------------------------
# LOAD IMPROVED MODEL
# --------------------------------------------------

def load_model():
    global model, classes, IMAGE_SIZE, preprocess

    if model is not None:
        return

    if not MODEL_PATH.exists():
        raise RuntimeError(f"Improved model not found: {MODEL_PATH}")

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    classes = checkpoint["classes"]
    IMAGE_SIZE = int(checkpoint.get("image_size", 192))

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    preprocess = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    print("Improved RadiaSense model loaded.", flush=True)
    print("Classes:", classes, flush=True)
    print("Image size:", IMAGE_SIZE, flush=True)


# --------------------------------------------------
# HOME
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "project": "RadiaSense",
        "message": "RadiaSense API is running successfully",
        "status": "Online",
        "supported_scans": ["Chest X-Ray"],
        "model": "Improved ResNet18",
        "database": "SQLite",
        "history": "Enabled",
        "pdf_reports": "Enabled"
    }


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "RadiaSense Backend"
    }


# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------

@app.get("/model/info")
def model_info():
    try:
        load_model()

        return {
            "model": "ResNet18 Fine-Tuned",
            "scan_type": "Chest X-Ray",
            "classes": classes,
            "image_size": IMAGE_SIZE,
            "device": str(DEVICE),
            "status": "Loaded"
        }

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


# --------------------------------------------------
# X-RAY PREDICTION
# --------------------------------------------------

@app.post("/predict/xray")
async def predict_xray(file: UploadFile = File(...)):
    try:
        load_model()

        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Please upload an image."
            )

        try:
            original_image = Image.open(
                BytesIO(image_bytes)
            ).convert("RGB")

        except (UnidentifiedImageError, OSError):
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is not a valid image."
            )

        resized_image = original_image.resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        )

        image_array = np.asarray(
            resized_image,
            dtype=np.float32
        ) / 255.0

        input_tensor = preprocess(
            original_image
        ).unsqueeze(0).to(DEVICE)

        # PREDICTION

        with torch.no_grad():
            outputs = model(input_tensor)

            probability_tensor = torch.softmax(
                outputs,
                dim=1
            )[0]

            predicted_index = int(
                torch.argmax(probability_tensor).item()
            )

        predicted_class = classes[predicted_index]

        confidence = float(
            probability_tensor[predicted_index].item()
        ) * 100

        probability_values = {
            classes[i]: round(
                float(probability_tensor[i].item()) * 100,
                2
            )
            for i in range(len(classes))
        }

        # GRAD-CAM

        input_tensor.requires_grad_(True)

        target_layers = [model.layer4[-1]]

        with GradCAM(
            model=model,
            target_layers=target_layers
        ) as cam:

            grayscale_cam = cam(
                input_tensor=input_tensor,
                targets=[
                    ClassifierOutputTarget(predicted_index)
                ]
            )[0]

        heatmap_image = show_cam_on_image(
            image_array,
            grayscale_cam,
            use_rgb=True
        )

        # ENCODE HEATMAP

        heatmap_pil = Image.fromarray(heatmap_image)

        buffer = BytesIO()
        heatmap_pil.save(buffer, format="PNG")

        heatmap_base64 = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

        # SAVE HISTORY

        filename = Path(
            file.filename or "uploaded_xray"
        ).name[:255]

        history_id = save_prediction(
            filename=filename,
            prediction=predicted_class,
            confidence=confidence,
            probabilities=probability_values
        )

        # SAVE GRAD-CAM IMAGE FOR PDF REPORT

        heatmap_path = HEATMAP_DIR / f"{history_id}_gradcam.png"
        heatmap_pil.save(heatmap_path, format="PNG")

        # API RESPONSE

        return {
            "success": True,
            "history_id": history_id,
            "scan_type": "Chest X-Ray",
            "prediction": predicted_class,
            "confidence": round(confidence, 2),
            "probabilities": probability_values,
            "heatmap": heatmap_base64,
            "report_url": f"/reports/{history_id}",
            "explanation": (
                "Grad-CAM highlights image regions that "
                "influenced the model prediction. "
                "These highlights are not proof of disease."
            ),
            "disclaimer": (
                "Experimental research prototype only. "
                "Not clinically validated and not a medical diagnosis."
            )
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"X-ray analysis failed: {str(error)}"
        )


# --------------------------------------------------
# PDF REPORT GENERATION
# --------------------------------------------------

@app.get("/reports/{history_id}")
def generate_pdf_report(history_id: int):
    try:
        # FIND SAVED PREDICTION

        with get_db_connection() as connection:
            record = connection.execute("""
                SELECT *
                FROM prediction_history
                WHERE id = ?
            """, (history_id,)).fetchone()

        if record is None:
            raise HTTPException(
                status_code=404,
                detail="Prediction record not found."
            )

        record = dict(record)

        # CREATE PDF IN MEMORY

        pdf_buffer = BytesIO()

        document = SimpleDocTemplate(
            pdf_buffer,
            pagesize=A4,
            rightMargin=20 * mm,
            leftMargin=20 * mm,
            topMargin=18 * mm,
            bottomMargin=18 * mm
        )

        styles = getSampleStyleSheet()

        title_style = ParagraphStyle(
            "RadiaSenseTitle",
            parent=styles["Title"],
            fontSize=23,
            textColor=colors.HexColor("#173B63"),
            alignment=TA_CENTER,
            spaceAfter=8
        )

        subtitle_style = ParagraphStyle(
            "RadiaSenseSubtitle",
            parent=styles["Normal"],
            fontSize=10,
            textColor=colors.HexColor("#65758B"),
            alignment=TA_CENTER,
            spaceAfter=20
        )

        section_style = ParagraphStyle(
            "SectionHeading",
            parent=styles["Heading2"],
            fontSize=13,
            textColor=colors.HexColor("#173B63"),
            spaceBefore=15,
            spaceAfter=8
        )

        body_style = ParagraphStyle(
            "ReportBody",
            parent=styles["BodyText"],
            fontSize=9,
            leading=14
        )

        story = []

        story.append(Paragraph("RadiaSense", title_style))
        story.append(
            Paragraph("AI Imaging Assistant · Chest X-ray Analysis Report",
                      subtitle_style)
        )

        story.append(Paragraph("Prediction Summary", section_style))

        prediction_color = (
            "#C34835"
            if "PNEUMONIA" in record["prediction"].upper()
            else "#16804B"
        )

        summary_data = [
            ["Report ID", f"RS-{record['id']:05d}"],
            ["Image filename", escape(record["filename"])],
            ["Scan type", "Chest X-Ray"],
            ["Model prediction",
             Paragraph(
                 f'<font color="{prediction_color}"><b>{escape(record["prediction"])}</b></font>',
                 body_style
             )],
            ["Prediction confidence", f"{record['confidence']:.2f}%"],
            ["Analysis date", escape(record["created_at"])]
        ]

        summary_table = Table(
            summary_data,
            colWidths=[48 * mm, 112 * mm]
        )

        summary_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EEF3F8")),
            ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#344054")),
            ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#DCE3EB")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 9),
            ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ("TOPPADDING", (0, 0), (-1, -1), 9),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 9)
        ]))

        story.append(summary_table)

        # CLASS PROBABILITIES

        story.append(Paragraph("Class Probabilities", section_style))

        probability_data = [
            ["Class", "Probability"],
            ["NORMAL", f"{record['normal_probability']:.2f}%"],
            ["PNEUMONIA", f"{record['pneumonia_probability']:.2f}%"]
        ]

        probability_table = Table(
            probability_data,
            colWidths=[80 * mm, 80 * mm]
        )

        probability_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#173B63")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#DCE3EB")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("ALIGN", (1, 0), (1, -1), "CENTER"),
            ("PADDING", (0, 0), (-1, -1), 9)
        ]))

        story.append(probability_table)

        # GRAD-CAM IMAGE

        story.append(Paragraph("Grad-CAM Explanation", section_style))

        heatmap_path = HEATMAP_DIR / f"{history_id}_gradcam.png"

        if heatmap_path.exists():
            with Image.open(heatmap_path) as heatmap:
                width, height = heatmap.size

            max_width = 145 * mm
            max_height = 100 * mm

            scale = min(
                max_width / width,
                max_height / height
            )

            story.append(
                PDFImage(
                    str(heatmap_path),
                    width=width * scale,
                    height=height * scale
                )
            )

            story.append(Spacer(1, 8))

            story.append(Paragraph(
                "Grad-CAM highlights image regions that influenced the "
                "model prediction. These highlighted areas are not proof "
                "of disease and must not be used alone for medical decisions.",
                body_style
            ))

        else:
            story.append(Paragraph(
                "A Grad-CAM image is not available for this historical record.",
                body_style
            ))

        # DISCLAIMER

        story.append(Paragraph("Important Disclaimer", section_style))

        story.append(Paragraph(
            "<b>Research prototype only.</b> RadiaSense is an experimental "
            "educational AI project. It is not clinically validated and "
            "does not provide a medical diagnosis. The prediction and "
            "visualization must not be used to diagnose, treat, or make "
            "healthcare decisions. Consult a qualified medical professional.",
            body_style
        ))

        story.append(Spacer(1, 20))

        story.append(Paragraph(
            "Generated by RadiaSense AI Imaging Assistant",
            subtitle_style
        ))

        document.build(story)

        pdf_buffer.seek(0)

        return StreamingResponse(
            pdf_buffer,
            media_type="application/pdf",
            headers={
                "Content-Disposition":
                    f'attachment; filename="RadiaSense_Report_{history_id}.pdf"'
            }
        )

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"PDF report generation failed: {str(error)}"
        )


# --------------------------------------------------
# PREDICTION HISTORY
# --------------------------------------------------

@app.get("/history")
def get_prediction_history(
    limit: int = Query(default=100, ge=1, le=500)
):
    try:
        with get_db_connection() as connection:
            rows = connection.execute("""
                SELECT
                    id,
                    filename,
                    prediction,
                    confidence,
                    normal_probability,
                    pneumonia_probability,
                    created_at
                FROM prediction_history
                ORDER BY id DESC
                LIMIT ?
            """, (limit,)).fetchall()

            total = connection.execute("""
                SELECT COUNT(*) AS total
                FROM prediction_history
            """).fetchone()["total"]

        records = [dict(row) for row in rows]

        return {
            "success": True,
            "total_records": total,
            "returned_records": len(records),
            "history": records
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to retrieve prediction history: {str(error)}"
        )


# --------------------------------------------------
# HISTORY SUMMARY
# --------------------------------------------------

@app.get("/history/summary")
def history_summary():
    try:
        with get_db_connection() as connection:
            total = connection.execute("""
                SELECT COUNT(*) AS total
                FROM prediction_history
            """).fetchone()["total"]

            normal = connection.execute("""
                SELECT COUNT(*) AS total
                FROM prediction_history
                WHERE prediction = 'NORMAL'
            """).fetchone()["total"]

            pneumonia = connection.execute("""
                SELECT COUNT(*) AS total
                FROM prediction_history
                WHERE prediction = 'PNEUMONIA'
            """).fetchone()["total"]

        return {
            "success": True,
            "total_predictions": total,
            "normal_predictions": normal,
            "pneumonia_predictions": pneumonia
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to retrieve history summary: {str(error)}"
        )

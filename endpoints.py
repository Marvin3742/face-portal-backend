import torch
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
import tempfile
from e4e.pipeline import load_model, pipeline, run_alignment, display_alongside_source_image
import tempfile, os, io
from PIL import Image   

modelpath = "../encoder4editing/e4e/pretrained_models/e4e_ffhq_encode.pt"
net, device = load_model(modelpath)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"message": "FacePortal is now live!"}

@app.post("/generate")
async def generate(file: UploadFile = File(...), age_factor: int = Form(0)):
    print(f"Received file: {file.filename}, age_factor: {age_factor}")
    tmp_path = None
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        with Image.open(tmp_path) as img:
            if img.mode not in ("RGB", "L"):
                #print(f"Converting from {img.mode} to RGB")
                img = img.convert("RGB")
                img.save(tmp_path)

        # Run image generation pipeline
        generated_img = pipeline(tmp_path, net, device, age_factor)

        ext = os.path.splitext(file.filename)[1].lower()
        format_map = {
            ".jpg": ("JPEG", "image/jpeg"),
            ".jpeg": ("JPEG", "image/jpeg"),
            ".png": ("PNG", "image/png"),
            ".webp": ("WEBP", "image/webp"),
            ".gif": ("GIF", "image/gif")
        }
        img_format, media_type = format_map.get(ext, ("JPEG", "image/jpeg"))

        # Convert generated image to bytes
        img_bytes = io.BytesIO()
        generated_img.save(img_bytes, format=img_format)
        img_bytes.seek(0)

        return StreamingResponse(img_bytes, media_type=media_type)

    except Exception as e:
        print(f"Error during image generation: {e}")
        return JSONResponse(status_code=500, content={"message": f"{str(e)}"})

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/review")
async def submit_review(
    rating: int = Form(...),
    message: str = Form("")
):
    try:
        #print(f"⭐ Received review: {rating}/5 - {message}")
        return JSONResponse(
            content={"message": "Review submitted successfully"},
            status_code=200
        )
    except Exception as e:
        return JSONResponse(
            content={"message": f"Failed to submit review: {str(e)}"},
            status_code=500
        )



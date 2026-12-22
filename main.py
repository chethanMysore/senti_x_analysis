import uuid
from datetime import datetime, timezone

import cv2
import ollama
from chandra.output import parse_markdown
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from config import GET_OLLAMA_CHAT_CONFIG, MAX_EDGE, MAX_OUTPUT_TOKENS, NUM_CTX
from db import DataBaseInterface
from models import models
from utils import encode_img_to_base64, read_img_bytes

app = FastAPI()

allowed_origins = ["http://localhost", "http://localhost:8080"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {"message": "Welcome to Senti_X_Analysis"}


@app.get("/items/{item_id}")
async def get_item(item_id: int):
    return {"item_id": item_id}


@app.get("/users")
async def get_users():
    return ["Bean", "Eli"]


@app.get("/users/me")
async def get_current_user():
    return {"user_id": "The Current User"}


@app.get("/users/{user_id}")
async def get_user(user_id: str):
    return {"user_id": f"This is the user with user_id: {user_id}"}


@app.get("/models/model_info/{model_name}")
async def get_model_info(model_name: models.ModelName):
    if model_name is models.ModelName.UNet:
        return {"model_info": "The versatile multi-level CNN for image segmentation"}
    if model_name.value == "WNet":
        return {
            "model_info": "A double encoder decoder multi-level CNN for unsupervised image segmentation"
        }
    if model_name is models.ModelName.ResNet:
        return {
            "model_info": "A residual network capable of dealing with timeseries data"
        }
    return {"error": "Model not found!"}


@app.get("/models")
async def get_all_models():
    db = DataBaseInterface()
    try:
        db.connect_to_db()
        res = db.get_all_data(table_name="AIModel")
        return res
    except Exception as ex:
        return {"error": f"DB Connection Error: {ex}"}
    finally:
        db.close_connection()


@app.post("/models/create")
async def create_model(model: models.AIModel):
    model.modelid = str(uuid.uuid4())
    cur_time = datetime.now(timezone.utc).isoformat()
    model.created_at = cur_time
    model.modified_at = cur_time
    db = DataBaseInterface()
    try:
        db.connect_to_db()
        data = [tuple(vars(model).values())]
        res = db.insert_data(table_name="AIModel", data=data)
        return res
    except Exception as ex:
        return {"error": f"DB Connection Error: {ex}"}
    finally:
        db.close_connection()


@app.post("/models/get_base64string")
async def get_base64string(img_path: str):
    try:
        img_data = cv2.imread(img_path)
        b64_str = encode_img_to_base64(img_data=img_data)
        return {"b64_str": b64_str}
    except Exception as ex:
        return {"error": f"Error processing the request: {ex}"}


@app.post("/images/detect_edge")
async def detect_boundary(file: UploadFile = File(...)):
    img_bytes = await file.read()
    mime_type = file.content_type

    if img_bytes is not None:
        try:
            img_data = read_img_bytes(img_bytes=img_bytes)
            if img_data is None:
                return {"error": "Invalid or corrupted image"}

            gray_img = cv2.cvtColor(img_data, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray_img, (5, 5), 0)
            edges = cv2.Canny(blurred, threshold1=50, threshold2=150)
            contours, _ = cv2.findContours(
                edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            op_img = img_data.copy()
            cv2.drawContours(op_img, contours, -1, (0, 255, 0), 2)
            img_str = encode_img_to_base64(img_data=op_img, mime_type=mime_type)
            return {"op_img": img_str}

        except Exception as ex:
            return {"error": f"Data IO Error: {ex}"}
    return {"error": "No Image"}


@app.post("/images/detect_prescription")
async def detect_prescription(file: UploadFile = File(...)):
    img_bytes = await file.read()

    if img_bytes is not None:
        try:
            img_data = read_img_bytes(img_bytes=img_bytes)
            if img_data is None:
                return {"error": "Invalid or corrupted image"}
            if max(img_data.shape[:2]) > MAX_EDGE:
                img_data = cv2.resize(
                    img_data, (MAX_EDGE, MAX_EDGE), interpolation=cv2.INTER_LANCZOS4
                )
            img_data = encode_img_to_base64(img_data=img_data)
            resp = ollama.chat(
                model="chandra-ocr-2-fixed:latest",
                messages=GET_OLLAMA_CHAT_CONFIG([img_data]),
                think=False,
                options={"num_ctx": NUM_CTX, "num_predict": MAX_OUTPUT_TOKENS},
            )
            result = resp["message"]["content"]
            result = parse_markdown(result)
            return {"prescription": result}

        except Exception as ex:
            print(f"Unable to process request: {ex}")
            return {"error": f"Unable to process request: {ex}"}
    return {"error": "No Image"}

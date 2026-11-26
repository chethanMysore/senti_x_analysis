import uuid
from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from db import DataBaseInterface
from models import models, edges
from utils import read_base64_img, encode_img_to_base64
import cv2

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


@app.post("/edges/boundary")
async def detect_boundary(data: edges.Edge):
    if data is not None and data.img_data is not None:
        try:
            img_data = read_base64_img(data.img_data)
            if img_data is not None:
                gray_img = cv2.cvtColor(img_data, cv2.COLOR_BGR2GRAY)
                blurred = cv2.GaussianBlur(gray_img, (5, 5), 0)
                edges = cv2.Canny(blurred, threshold1=50, threshold2=150)
                contours, _ = cv2.findContours(
                    edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                op_img = img_data.copy()
                cv2.drawContours(op_img, contours, -1, (0, 255, 0), 2)
                img_str = encode_img_to_base64(
                    img_data=op_img, mime_type=data.img_mime_type
                )
                return {"op_img": img_str}
        except Exception as ex:
            return {"error": f"Data IO Error: {ex}"}
    return {"error": "No Image"}


# img_data = img_data.split(",", 1)[1]
# img_bytes = base64.b64decode(img_data)
# np_arr = np.frombuffer(img_bytes, uint8)
# img_data = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
# img_data = cv2.cvtColor(img_data, cv2.COLOR_BGR2GRAY)

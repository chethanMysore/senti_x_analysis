from pydantic import BaseModel
from strenum import StrEnum


class AIModel(BaseModel):
    modelid: str
    modelname: str
    created_at: str
    modified_at: str


class AIModelUpdate(BaseModel):
    modelid: str
    modelname: str


class AIModelInfo(BaseModel):
    modelid: str
    version: str
    description: str
    model_image: str
    img_mime_type: str


class AIModelRun(BaseModel):
    modelid: str
    runid: str
    exec_start: str
    exec_end: str
    exec_duration: int
    nickname: str
    exec_status: str


class ModelName(StrEnum):
    WNet = "WNet"
    ResNet = "ResNet"
    UNet = "UNet"

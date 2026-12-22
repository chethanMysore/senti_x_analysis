from pydantic import BaseModel


class RequestBody(BaseModel):
    img_data: str
    img_mime_type: str

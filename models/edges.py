from pydantic import BaseModel


class Edge(BaseModel):
    img_data: str
    img_mime_type: str

import base64

import cv2
import numpy as np


def read_base64_img(img_str):
    # Strip data uri header if present
    if "," in img_str:
        img_str = img_str.split(",", 1)[1]
    # Decode base64 string to raw bytes
    img_bytes = base64.b64decode(img_str)

    # convert bytes to 1D numpy arr
    np_arr = np.frombuffer(img_bytes, np.uint8)

    # Decode Numpy Arr into an opencv BGR image
    img_data = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    return img_data


def encode_img_to_base64(img_data, mime_type=None):
    ext = ".png"
    if mime_type is not None:
        ext = f".{mime_type.split('/')[1]}"
    success, buffer = cv2.imencode(ext, img_data)
    if not success:
        raise ValueError("Could not encode image to the specified format")
    b64_str = base64.b64encode(buffer).decode("utf-8")
    if mime_type is not None:
        return f"data:{mime_type};base64,{b64_str}"
    return b64_str


def read_img_bytes(img_bytes):
    np_arr = np.frombuffer(img_bytes, np.uint8)
    img_data = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    return img_data

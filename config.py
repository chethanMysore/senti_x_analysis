DB_CONNECTION_STRING = "/home/chethan/project-repo/Learning/sqlite3_data/sentix.db"
MAX_EDGE = 1280
MAX_OUTPUT_TOKENS = 4096
NUM_CTX = 8192


def GET_OLLAMA_CHAT_CONFIG(images):
    return [
        {
            "role": "user",
            "content": "Extract text and tables as HTML.",
            "images": images,
        }
    ]

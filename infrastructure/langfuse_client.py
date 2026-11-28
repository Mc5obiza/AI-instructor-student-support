from langfuse import get_client
from langfuse.langchain import CallbackHandler

langfuse = get_client()

def get_langfuse_handler():
    return CallbackHandler()
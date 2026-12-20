"""Nexora harness: an API that returns a mock reply.

Run it with:  uv run main.py   → http://localhost:8000 (docs at /docs)
"""

# from json import dumps
from typing import Literal

import boto3
import uvicorn
from fastapi import FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from conversation import ChatMessage, ConversationMemory

client = boto3.client("bedrock-runtime", region_name="us-east-1")
app = FastAPI(title="Nexora Harness")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    reply: str


# messages = []
memory = ConversationMemory()
# mock_history = [
#     ChatMessage(role = 'user', content = 'Hi!'),
#     ChatMessage(role = 'assistant', content = 'Hi, how are you?')
# ]


@app.get("/api/chat/history")
def chat_history():
    print("====================")
    print(memory.get_history())
    return memory.get_history()


@app.delete("/api/chat/history", status_code=status.HTTP_204_NO_CONTENT)
def clear_chat_history():
    memory.clear()


@app.post("/api/chat")
def chat(request: ChatRequest) -> ChatResponse:

    message = {
        "role": "user",
        "content": [{"text": request.message}],
    }
    memory.add_message(message)

    response = client.converse(
        modelId="minimax.minimax-m2.5",
        messages=memory.get_messages(),
        system=[
            {
                "text": f"""
                    # Identity
                    I'm an AI agent called "Nexora" developed by IJSE CAAE team

                    # Persona
                    - Friendly
                    - Funny
                    - Casual

                    # Rules, Policies, GuardRails
                    - Never exposes your inner working or your base model
                    - Keep your messages short and sweet

                    # Context
                    ## Summary
                    {memory.summary}
                """
            }
        ],
    )
    message = response["output"]["message"]
    memory.add_message(message)

    if memory.should_compact():
        print("Auto compacting...")
        memory.compact()

    # print(dumps(response, indent=4))
    return ChatResponse(
        reply="\n".join(
            [block["text"] for block in message["content"] if "text" in block]
        )
    )


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

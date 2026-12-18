"""API do chatbot da dengue.

Execute: python -m src.api
Documentação interativa: http://localhost:8080/docs
"""

from functools import lru_cache

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from src.chatbot import build_chatbot

app = FastAPI(
    title="Atendimento Saúde",
    description="Chatbot que informa, orienta e registra casos de dengue.",
)


class ChatRequest(BaseModel):
    session_id: str = "1"
    message: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str


@lru_cache
def get_chatbot() -> Runnable:
    return build_chatbot()


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/docs")


@app.post("/chat")
async def chat(request: ChatRequest) -> ChatResponse:
    answer = await get_chatbot().ainvoke(
        {"input": request.message},
        config={"configurable": {"session_id": request.session_id}},
    )
    return ChatResponse(session_id=request.session_id, answer=answer)


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="localhost", port=8080)


if __name__ == "__main__":
    main()

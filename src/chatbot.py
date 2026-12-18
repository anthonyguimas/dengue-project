"""Chatbot de atendimento sobre a dengue.

Cada mensagem é classificada e enviada para uma de três rotas:
  1 - dúvidas sobre a dengue, respondidas com base no PDF (RAG)
  2 - saudações e assuntos fora do tema
  3 - registro de um caso de dengue (nome e idade vão para um CSV)

Antes da primeira execução, indexe o PDF: python -m src.rag.indexing --images
Execute: python -m src.chatbot [session_id]
"""

import sys
from operator import itemgetter

from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory

from src.chains.case_registration import build_registration_chain
from src.chains.classifier import Classification, Route, build_classifier_chain
from src.chains.general import build_general_chain
from src.chains.rag_questions import build_rag_chain
from src.common.llm import get_model
from src.memory.history import build_trimmer, get_session_history
from src.rag.vector_store import get_retriever


def build_chain() -> Runnable:
    """Chain sem memória: recebe {"input", "history"} e devolve a resposta em texto."""
    model = get_model(temperature=0.2)
    routes = {
        Route.DENGUE_QUESTION: build_rag_chain(model, get_retriever()),
        Route.GENERAL_TOPIC: build_general_chain(model),
        Route.CASE_REGISTRATION: build_registration_chain(model),
    }

    def route_message(inputs: dict) -> Runnable:
        classification: Classification = inputs["classification"]
        print(f">> Rota {classification.route.value}: {classification.route.name}")
        return routes[classification.route]

    classify = RunnablePassthrough.assign(classification=build_classifier_chain(model))
    return classify | RunnableLambda(route_message)


def build_chatbot() -> Runnable:
    chain_with_trimming = RunnablePassthrough.assign(history=itemgetter("history") | build_trimmer()) | build_chain()
    return RunnableWithMessageHistory(
        chain_with_trimming,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )


def chat(chatbot: Runnable, session_id: str) -> None:
    """Loop de conversa no terminal: 'sair' encerra, 'limpar' apaga o histórico e 'nova' abre outra sessão."""
    print("Digite 'sair' para encerrar, 'limpar' para apagar o histórico ou 'nova' para abrir outra conversa.")
    print(f"Sessão '{session_id}'")
    while True:
        try:
            question = input("\nVocê: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        command = question.lower()
        if command == "sair":
            break
        if command == "limpar":
            get_session_history(session_id).clear()
            print("Histórico apagado.")
            continue
        if command == "nova":
            session_id = str(int(session_id) + 1) if session_id.isdigit() else f"{session_id}-nova"
            print(f"Sessão '{session_id}'")
            continue
        answer = chatbot.invoke({"input": question}, config={"configurable": {"session_id": session_id}})
        print(f"\033[1;32mAssistente:\033[0m {answer}")


def main() -> None:
    session_id = sys.argv[1] if len(sys.argv) > 1 else "1"
    chat(build_chatbot(), session_id)


if __name__ == "__main__":
    main()

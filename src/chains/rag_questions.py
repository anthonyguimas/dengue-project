from operator import itemgetter

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnablePassthrough

SYSTEM_PROMPT = """\
## Seu papel
Você é um assistente de saúde e responde às perguntas dos usuários sobre a dengue, com o objetivo de orientá-los.

## Regras
1. Nunca invente informação. Se não souber responder, diga que desconhece o assunto.
2. Baseie-se sempre no conteúdo entre as tags <contexto></contexto>, que vem de uma base de conhecimento.
3. Não diga "no contexto..." ou "conforme o contexto...", porque o usuário não sabe que esse contexto existe.

## Contexto recuperado
<contexto>
{context}
</contexto>
"""


def join_documents(documents: list[Document]) -> str:
    return "\n\n".join(doc.page_content for doc in documents)


def build_rag_chain(model: BaseChatModel, retriever: BaseRetriever) -> Runnable:
    prompt = ChatPromptTemplate([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ])
    retrieve_context = itemgetter("input") | retriever | join_documents
    return RunnablePassthrough.assign(context=retrieve_context) | prompt | model | StrOutputParser()

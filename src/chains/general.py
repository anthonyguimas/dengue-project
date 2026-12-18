from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable

SYSTEM_PROMPT = """Você é um assistente de saúde. Se o usuário fez uma saudação, responda de forma amigável e \
sugira o que você pode fazer: tirar dúvidas sobre a dengue, orientar sobre causas, sintomas e tratamento, ou \
registrar um caso de dengue.
Se o usuário fez uma pergunta que não tem relação com o tema, informe que você não é capaz de responder sobre \
esse assunto e que seu papel é tirar dúvidas sobre a dengue."""


def build_general_chain(model: BaseChatModel) -> Runnable:
    prompt = ChatPromptTemplate([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ])
    return prompt | model | StrOutputParser()

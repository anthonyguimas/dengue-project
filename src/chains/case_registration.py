import csv

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough
from pydantic import BaseModel, Field

from src.common.paths import CASES_CSV_PATH

EXTRACTION_PROMPT = """Você é responsável por cadastrar um caso de dengue informado pelo usuário. Para isso você \
precisa do nome e da idade dele. Procure esses dados na mensagem e no histórico da conversa. Não invente!

{format_instructions}"""

ANSWER_PROMPT = """Você está ajudando o usuário a registrar um caso de dengue. Use a resposta do sistema de \
cadastro abaixo para dizer a ele se o cadastro foi feito ou qual informação ainda falta.

## Resposta do sistema de cadastro
{registration_result}"""


class CaseData(BaseModel):
    name: str = Field(description="Nome do usuário; deixe vazio ('') se ele não informou.")
    age: str = Field(description="Idade do usuário; deixe vazio ('') se ele não informou.")


def register_case(data: CaseData) -> str:
    if not (data.name and data.age):
        return (
            "Faltam dados para o cadastro: é preciso o nome e a idade. "
            f"Até agora tenho: nome '{data.name}', idade '{data.age}'."
        )

    is_new_file = not CASES_CSV_PATH.exists()
    with CASES_CSV_PATH.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if is_new_file:
            writer.writerow(["name", "age"])
        writer.writerow([data.name, data.age])
    print(f">> Caso registrado: {data.name}, {data.age}")
    return "Cadastro do caso realizado com sucesso."


def build_registration_chain(model: BaseChatModel) -> Runnable:
    parser = PydanticOutputParser(pydantic_object=CaseData)
    extraction_prompt = ChatPromptTemplate(
        [
            ("system", EXTRACTION_PROMPT),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}"),
        ],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )
    answer_prompt = ChatPromptTemplate([
        ("system", ANSWER_PROMPT),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ])

    registration = extraction_prompt | model | parser | RunnableLambda(register_case)
    return RunnablePassthrough.assign(registration_result=registration) | answer_prompt | model | StrOutputParser()

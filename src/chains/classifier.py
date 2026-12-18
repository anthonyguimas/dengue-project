from enum import IntEnum

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

SYSTEM_PROMPT = """Você é um especialista em classificação. Você receberá perguntas do usuário e precisará \
classificá-las da melhor forma entre as opções estabelecidas.
Preste atenção também ao histórico da conversa: durante um registro de caso o assistente pode ter pedido mais \
informações ao usuário, e a resposta dele deve continuar na mesma opção.

{format_instructions}"""


class Route(IntEnum):
    DENGUE_QUESTION = 1
    GENERAL_TOPIC = 2
    CASE_REGISTRATION = 3


class Classification(BaseModel):
    route: Route = Field(
        description="1 se o usuário pede informações ou orientações sobre a dengue (inclusive gráficos e figuras); "
        "2 se for uma saudação ou um tema que não é sobre a dengue; "
        "3 se o usuário quer registrar um caso de dengue, diz que está com dengue ou está respondendo "
        "aos dados pedidos para esse registro."
    )


def build_classifier_chain(model: BaseChatModel) -> Runnable:
    parser = PydanticOutputParser(pydantic_object=Classification)
    prompt = ChatPromptTemplate(
        [
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}"),
        ],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )
    return prompt | model | parser

from src.common.llm import get_model


def main() -> None:
    response = get_model().invoke("Este é um teste. Se você recebeu a requisição responda 'Teste OK'.")
    print(response.text)


if __name__ == "__main__":
    main()

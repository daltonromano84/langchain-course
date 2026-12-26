
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Carrega as variáveis de ambiente do arquivo .env
load_dotenv()


def check_api_key():
    """Verifica se a API Key está configurada."""

    if not os.getenv("GROQ_API_KEY"):
        raise Exception("GROQ_API_KEY não configurada")


def implement_gpt_oss_20b_model():
    """Instancia o modelo GPT-OSS 20B."""

    return ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0,
        max_retries=2
    )


def implement_gpt_oss_120b_model():
    """Instancia o modelo GPT-OSS 120B."""

    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.5,
        max_retries=2
    )


def implement_query_model(model, prompt):
    """Envia uma pergunta ao modelo."""

    messages = [
        ("system", "You are a helpful assistant."),
        ("human", prompt)
    ]

    response = model.invoke(messages)

    return response.content


def implement_compare_models(prompt):
    """Compara as respostas dos dois modelos."""

    oss20b = implement_gpt_oss_20b_model()
    oss120b = implement_gpt_oss_120b_model()

    return {
        "GPT-OSS 20B": implement_query_model(oss20b, prompt),
        "GPT-OSS 120B": implement_query_model(oss120b, prompt)
    }


def main():

    print("Groq Model Switching - LangChain")
    print("=" * 60)

    try:

        # Valida a API Key
        check_api_key()

        print("API Key configurada com sucesso!")

        # Solicita uma pergunta ao usuário
        prompt = input("\nDigite sua pergunta: ")

        # Consulta os dois modelos
        comparison = implement_compare_models(prompt)

        # Exibe as respostas
        for model, response in comparison.items():

            print("\n" + "=" * 60)
            print(f"Modelo: {model}")
            print("=" * 60)
            print(response)

    except Exception as e:

        print(f"Erro: {e}")


if __name__ == "__main__":
    main()

"""OpenAI adapter construction is separate from the offline checks."""


EMBEDDING_MODEL = "text-embedding-3-small"


def embedding_model():
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model=EMBEDDING_MODEL, max_retries=0, request_timeout=90)


def chat_model():
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model="gpt-6.1-terra", use_responses_api=True,
                      store=False, max_retries=0, max_tokens=1500)


def openai_models():
    return embedding_model(), chat_model()

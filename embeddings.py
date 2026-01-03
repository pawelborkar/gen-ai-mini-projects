import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OpenAI_API_KEY"))
model = os.getenv("EMBEDDING_MODEL")


def create_embedding(text, model=model):
    text = text.replace("\n", " ")

    response = client.embeddings.create(
        input=[text],
        model=model,
    )
    embedding = response.data[0].embedding
    return embedding


# print("~~~~~~~~~~~~~~~~~~~~~ Output ~~~~~~~~~~~~~~~~~~~~")

text = """

- To improve the reliability and performance of LLMs, one of the important prompt engineering techniques is to break tasks into its subtasks.
- Once those subtasks have been identified, the LLM is prompted with a subtask and then its response is used as input to another prompt.
- This is what's referred to as prompt chaining, where a task is split into subtasks with the idea to create a chain of prompt operations.
- Prompt chaining is useful to accomplish complex tasks which an LLM might struggle to address if prompted with a very detailed prompt.
- Besides achieving better performance, prompt chaining helps to boost the transparency of your LLM application, increases controllability, and reliability.
- This means that you can debug problems with model responses much more easily and analyse and improve performance in the different stages that need improvement.
- Prompt chaining is particularly useful when building LLM-powered conversational assistants and improving the personalisation and user experience of your applications. For e.g. chatbots, Q&A chatbot, support assistant, etc

"""
# print(get_embedded(text, model))

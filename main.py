from dotenv import load_dotenv
import os
import sys
from groq import Groq

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
model = os.getenv("MODEL")
temperature = os.getenv("MODEL_TEMPERATURE")
max_tokens = os.getenv("MODEL_MAX_TOKENS")

# TODO: Desing prompts for
# 1. Summarization
# 2. Rewriting
# 3. Brainstorming

def logger(filename="llm_response.txt", prompt=None, output=None):
    with open("llm_response.txt", 'a', encoding='utf-8') as f:
        f.write(f"Prompt: {prompt} \n ")
        f.write(f"Output: {output} \n")
        f.write(f"{'~' * 40 } + \n")


def rewriting(text):
    prompt = f"""
    You are a highly competent rewriter.
    Rewrite the content between the delimitters: ### into the detailed yet simple steps(if possible) in the following manner along with a link to the product or content for reference:
        Step 1: ...
        Step 2: ...
        .
        .
        .
        Step N: 
    ###
    {text}
    ###
    """

    response = client.chat.completions.create(
            model=model,
            messages=[{"role":"user", "content": prompt}],
            temperature=0.1,
            max_tokens=2000
            )
    output = response.choices[0].message.content.strip()
    logger(prompt, output)
    return output


def get_completion(prompt, model=model, temperature=temperature, max_tokens=max_tokens):
    response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=500
            )
    return response.choices[0].message.content.strip()
    

_text = input("Enter the text: ")
def summarization(text):
    prompt = f"""
    You are a highly intelligent and efficient summarization tool. Summarize the text between the delimitters. The delimitters are ###
    ###
    {text}
    ###
    """

    response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=500,
            )
    return  response.choices[0].message.content.strip()

def brainstorm(text):
    prompt = f"""
    You are a highly analytical, creative person. Brainstorm about the topic or idea between the delimitters ###
    ###
    {text}
    ###
    """

    response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.8,
            max_tokens=1000
            )
    output = response.choices[0].message.content.strip()
    logger(prompt, output)
    return output

print("-------Output-------")
# print(summarization(_text))
# print(rewriting(_text))
print(brainstorm(_text))

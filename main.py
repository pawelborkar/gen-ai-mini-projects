from dotenv import load_dotenv
import os

# from groq import Groq
from openai import OpenAI
from utils import logger

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
# client = OpenAI(api_key=os.environ.get("GROQ_API_KEY"), base_url="https://api.groq.com/openai/v1",)
model = os.getenv("MODEL")
temperature = os.getenv("MODEL_TEMPERATURE")
max_tokens = os.getenv("MODEL_MAX_TOKENS")


# TODO: Desing prompts for
# 1. Summarization
# 2. Rewriting
# 3. Brainstorming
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
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=2000,
    )
    output = response.choices[0].message.content.strip()
    return output


def get_completion(prompt, model=model, temperature=temperature, max_tokens=max_tokens):
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=500,
    )
    return response.choices[0].message.content.strip()


# _text = input("Enter the text: ")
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
    output = response.choices[0].message.content.strip()
    logger("summarization", prompt, output)
    return output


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
        # temperature=0.8,
        # max_tokens=1000
    )
    output = response.choices[0].message.content.strip()
    logger("brainstorm", prompt, output)
    return output


# This function follows the latest API structure by OpenAI as of November 2025
def quick_answer(text):
    prompt = f"""
    Answer the question in the most concise yet effective manner. The question is between the dilimitters $$$.
    $$$
    Let's think step by step.

    {text}
    $$$
    """

    response = client.responses.create(
        model=model,
        instructions="You're a highly intelligent and effective answering tool.",
        input=prompt,
    )
    output = response.output_text
    return output


def differentiator(text):
    prompt = f"""
    Using precise, valid and factual data compare the following content between the delimitters. Delimitters are ### 
    Show the output in the tabular format followed by the overall single winner as well as based on category or use cases.
    ###
    {text}
    ###
    """

    response = client.responses.create(
        model=model,
        instructions="You are a highly intelligent, effective yet concise and precise comparison tool.",
        input=prompt
    )
    return response.output_text


def dictionary(text):
    prompt = f"""
    You are a highly accurate dictionary and translation tool who translates the word between the delimmiters into Hindi, Marathi, French and Japanese. Give English meanings, synonyms, antonyms and few simple and easy examples using the word in day-to-day conversation. In the following manner

    Meaning: 

    Universally usage meaning in most of the sentence: 

    (Note: Show translations in the table format and don't include this note in the final output)
    Translations:
        Marathi:
        Hindi:
        French:
        Japanese:
            (Note: along with english alphabets for pronunciation in brackets and don't include this note in the final output)

    Synonyms:

    Antonyms:

    Sample use cases:
    (Note: Show which type of meaning we're referring to in the brackets with synonyms if the word has multiple meanings and don't include this note in the final output)

    and the delimitters are ###

    ###
    {text}
    ###
    """

    response = client.responses.create(
        model=model,
        instructions="You are a highly effective, accurate and intelligent dictionary and translation tool.",
        input=prompt
    )
    return response.output_text

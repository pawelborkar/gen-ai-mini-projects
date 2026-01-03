from chat import chatbot
import click
from embeddings import create_embedding
from main import dictionary, differentiator, quick_answer, rewriting
from rich.console import Console
from rich.markdown import Markdown
from utils import logger

console = Console()


@click.group()
def cli():
    pass


@cli.command()
def q_n_a():
    input = click.prompt("What's on your mind?")
    result = quick_answer(input)
    logger("Q&A", input, result)
    console.print(Markdown(result))


@cli.command()
def rewriter():
    input = click.prompt("Enter text to re-write")
    result = rewriting(input)
    logger("Re-writer", input, result)
    console.print(Markdown(result))


@cli.command()
def get_embedding():
    input = click.prompt("Enter text to create embeddings")
    result = create_embedding(input)
    logger("Embedding", input, result)
    console.print(result)


@cli.command()
def compare():
    input = click.prompt("Enter the topics/content you wanna compare")
    result = differentiator(input)
    logger("Comparison", input, result)
    console.print(Markdown(result))


@cli.command()
def know_the_word():
    input = click.prompt("Enter the word")
    result = dictionary(input)
    logger("Dictionary", input, result)
    console.print(Markdown(result))


@cli.command()
def chat():
    chatbot()
    # logger("Chatbot", input, result)
    # console.print(Markdown(result))


if __name__ == "__main__":
    cli()

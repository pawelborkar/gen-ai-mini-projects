import os
import click
from openai import OpenAI
from dotenv import load_dotenv
import tiktoken
from rich.console import Console
from rich.markdown import Markdown

# Load environment variables
load_dotenv()
console = Console()

# Initialize OpenAI client
# client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
client = OpenAI(api_key=os.environ.get("GROQ_API_KEY"), base_url="https://api.groq.com/openai/v1",)
model = os.getenv("MODEL")
encoding_model = os.getenv("ENCODING_MODEL")

# Initialize tokenizer
encoding = tiktoken.encoding_for_model(encoding_model)

# Conversation history
messages = [
    {"role": "system", "content": "You are a helpful assistant."}
]

# Settings
MAX_TOKENS = 8000

def count_tokens(messages):
    """Count total tokens in conversation"""
    total = 0
    for message in messages:
        total += len(encoding.encode(message["content"]))
    return total


def trim_messages(messages):
    """Remove old messages if over token limit"""
    while count_tokens(messages) > MAX_TOKENS and len(messages) > 1:
        # Keep system message (index 0), remove oldest user/assistant pair
        messages.pop(1)
        if len(messages) > 1:
            messages.pop(1)
    return messages


def chat(user_message):
    """Send message and get response"""
    
    # Add user message
    messages.append({"role": "user", "content": user_message})
    
    # Count tokens
    token_count = count_tokens(messages)
    console.print(Markdown(f"[Tokens: {token_count}]"))
    
    # Trim if needed
    if token_count > MAX_TOKENS:
        trim_messages(messages)
        console.print(Markdown(f"[Trimmed to: {count_tokens(messages)} tokens]"))
    
    # Call OpenAI
    response = client.chat.completions.create(
        model=model,
        messages=messages
    )
    
    # Get assistant's reply
    assistant_message = response.choices[0].message.content
    
    # Add to history
    messages.append({"role": "assistant", "content": assistant_message})
    
    return assistant_message


def chatbot():
    """Main chat loop"""
    print("Chat started! Type 'exit' to quit.\n")
    
    while True:
        user_input = click.prompt("You")
        # Check for exit
        if user_input.lower() == 'exit':
            console.print(Markdown("Goodbye!"))
            break
        
        # Get response
        try:
            response = chat(user_input)
            console.print(Markdown(f"\nAssistant: {response}\n"))
        except Exception as e:
            console.error(f"Error: {e}")

def logger(name, prompt=None, output=None):
    with open("llm_response.md", "a", encoding="utf-8") as f:
        f.write(f"{name}: ")
        f.write(f"Prompt: {prompt} \n ")
        f.write(f"Output: {output} \n")
        f.write(f"{'~' * 40} + \n")

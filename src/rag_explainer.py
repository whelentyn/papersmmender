import textwrap
import os
import requests
from dotenv import load_dotenv

load_dotenv()


def explain_with_openrouter(user_query, papers, model_name="meta-llama/llama-3.1-405b-instruct:free"):
    API_KEY = os.environ.get("OPENROUTER_API_KEY")

    context_lines = [f"- {row['title']} ({row['url']})" for _, row in papers.head(5).iterrows()]
    context = "\n".join(context_lines)

    prompt = f"""
You are an academic research assistant.

User query:
{user_query}

Top recommended papers:
{context}

For each paper, write 2-3 sentences explaining:
- How it relates to the user's query
- Key methods or ideas
- Why it is relevant for research

Format as clear bullet points.
"""

    response = requests.post(
        url="https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {API_KEY}",
        },
        json={
            "model": model_name,
            "messages": [
                {"role": "user", "content": prompt}
            ]
        }
    )

    if response.status_code != 200:
        raise Exception(f"OpenRouter API error: {response.status_code} - {response.text}")

    return response.json()["choices"][0]["message"]["content"]


def print_explanation(explanation):
    wrapper = textwrap.TextWrapper(width=100)
    for line in explanation.split("\n"):
        print(wrapper.fill(line))
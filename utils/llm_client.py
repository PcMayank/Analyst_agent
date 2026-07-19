import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def ask_llm(system_prompt: str, user_prompt: str, model="llama-3.3-70b-versatile") -> str:
    """
    Sends a prompt to the LLM and returns plain text response.
    Used across all agent steps for reasoning/decision-making.
    """
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.3,
    )
    return response.choices[0].message.content
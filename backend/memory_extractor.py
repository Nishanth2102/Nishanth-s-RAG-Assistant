
import os
import json
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    temperature=0
)


def extract_customer_memories(conversation_text):
    """
    Extract useful, non-sensitive customer facts.
    Return a dictionary containing memory key-value pairs.
    """

    prompt = f"""
You are a customer memory extraction assistant.

Extract useful, stable customer information from the conversation.

Examples:
- Customer name
- City or location
- Product preferences
- Communication preferences
- Relevant non-sensitive support preferences

Rules:
1. Extract only facts explicitly stated by the customer.
2. Do not treat assistant statements as customer facts.
3. Do not guess or invent information.
4. Do not extract passwords, API keys, payment card details,
   bank account details, or other sensitive credentials.
5. If the customer corrects an earlier fact, return the latest fact.
6. Return an empty JSON object if there is nothing useful to remember.
7. Return valid JSON only.

Conversation:
{conversation_text}

Expected format:
{{
    "name": "Arun",
    "location": "Coimbatore"
}}
"""

    response = llm.invoke(prompt)

    content = response.content

    if isinstance(content, list):
        text_content = ""

        for block in content:
            if isinstance(block, str):
                text_content += block
            elif isinstance(block, dict) and block.get("type") == "text":
                text_content += block.get("text", "")

        content = text_content

    if not isinstance(content, str):
        return {}

    content = content.strip()

    # Remove JSON markdown formatting if Gemini includes it
    if content.startswith("```"):
        content = content.replace("```json", "", 1)
        content = content.replace("```", "").strip()

    try:
        memories = json.loads(content)

        if not isinstance(memories, dict):
            return {}

        return {
            str(key).strip(): str(value).strip()
            for key, value in memories.items()
            if isinstance(key, str)
            and isinstance(value, (str, int, float))
            and str(key).strip()
            and str(value).strip()
        }

    except json.JSONDecodeError:
        print("Memory extraction returned invalid JSON.")
        return {}

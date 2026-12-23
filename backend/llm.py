import os, json
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from datetime import date
from sqlalchemy.orm import Session

from backend.database import engine
from backend.tools import (
    SEARCH_EVIDENCE_TOOL,
    LIST_SKILLS_TOOL,
    LOAD_SKILL_TOOL,
    execute_tool,
)


# Locate the environment file
env_path = Path(__file__).resolve().parent.parent / ".env"

# Load environment variables
load_dotenv(env_path)

# Read LLM configuration
api_key = os.getenv("LLM_API_KEY")
base_url = os.getenv("LLM_BASE_URL")
model_name = os.getenv("LLM_MODEL")

# Validate configuration
if not api_key or not base_url or not model_name:
    raise RuntimeError(
        "Missing LLM configuration in .env file."
    )

# Create LLM client
client = OpenAI(
    api_key=api_key,
    base_url=base_url,
    timeout=30.0,
    max_retries=2,
)

def chat(question: str) -> str:
    # Build conversation messages
    messages = [
        {
            "role": "system",
            "content": "You are a professional company research assistant.",
        },
        {
            "role": "user",
            "content": question,
        },
    ]

    # Send request to the LLM
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        stream=False,
    )
    # Extract the model's reply
    answer = response.choices[0].message.content

    if not answer:
        raise RuntimeError("The model returned an empty response.")

    return answer

def chat_with_tools(messages: list[dict], allow_tools: bool = True) -> dict:
    # Define available tools
    tools = [
        SEARCH_EVIDENCE_TOOL,
        LIST_SKILLS_TOOL,
        LOAD_SKILL_TOOL,
    ]

    # Send messages and tool definitions to the model
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        tools=tools,
        tool_choice="auto" if allow_tools else "none",
        stream=False,
        extra_body={
            "thinking": {
                "type": "disabled",
            }
        },
    )
    # Extract the assistant message
    message = response.choices[0].message
    # Extract token usage
    usage = response.usage
    return message, usage

if __name__ == "__main__":
    # Define research task context
    company = "Apple"
    cutoff_date = date(2024, 12, 31)

    # Build conversation messages
    messages = [
        {
            "role": "system",
            "content": (
                "You are a company research assistant. "
                "Use available tools to retrieve evidence "
                "before answering company-specific questions. "
                "Do not fabricate financial information."
            ),
        },
        {
            "role": "user",
            "content": (
                "Based on the uploaded financial reports, "
                "what are Apple's cash flow risks in 2024?"
            ),
        },
    ]

    # Call the model
    message, usage = chat_with_tools(messages)

    # Execute tool calls
    if message.tool_calls:
        with Session(engine) as session:
            for tool_call in message.tool_calls:
                tool_name = tool_call.function.name

                arguments = json.loads(
                    tool_call.function.arguments
                )

                # Execute the requested tool
                results = execute_tool(
                    tool_name=tool_name,
                    arguments=arguments,
                    session=session,
                    company=company,
                    cutoff_date=cutoff_date,
                )

                # Print tool information
                print("Tool name:", tool_name)
                print("Arguments:", arguments)
                print("Results count:", len(results))

                # Print retrieved evidence
                for item in results:
                    print("Title:", item["title"])
                    print("Score:", item["score"])
                    print("Text:", item["text"][:200])
                    print("-" * 50)

    else:
        print("Model answer:", message.content)
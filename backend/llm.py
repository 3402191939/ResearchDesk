import os, json
from pathlib import Path
from dotenv import load_dotenv
from functools import lru_cache
from openai import (
    OpenAI,
    APIError,
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    PermissionDeniedError,
    RateLimitError,
    BadRequestError,
    APIStatusError,
)
from datetime import date
from sqlalchemy.orm import Session

from backend.database import engine
from backend.exceptions import LLMError
from backend.tools import (
    SEARCH_EVIDENCE_TOOL,
    LIST_SKILLS_TOOL,
    LOAD_SKILL_TOOL,
    SEARCH_MEMORIES_TOOL,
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
    raise LLMError(
        error_type="missing_llm_configuration",
        message="Missing LLM configuration in .env file.",
    )

@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    # Initialize the client on first use
    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=30.0,
        max_retries=2,
    )

def request_completion(**kwargs):
    try:
        response = get_client().chat.completions.create(
            model=model_name,
            stream=False,
            **kwargs,
        )

    except APITimeoutError as exc:
        raise LLMError(
            error_type="model_timeout",
            message="The model request timed out.",
            retryable=True,
        ) from exc

    except APIConnectionError as exc:
        raise LLMError(
            error_type="model_connection_error",
            message="Unable to connect to the model service.",
            retryable=True,
        ) from exc

    except AuthenticationError as exc:
        raise LLMError(
            error_type="model_authentication_error",
            message="Model authentication failed.",
        ) from exc

    except PermissionDeniedError as exc:
        raise LLMError(
            error_type="model_permission_denied",
            message="Model access permission denied.",
        ) from exc

    except RateLimitError as exc:
        raise LLMError(
            error_type="model_rate_limit",
            message="Model request rate limit exceeded.",
            retryable=True,
        ) from exc

    except BadRequestError as exc:
        raise LLMError(
            error_type="model_bad_request",
            message="The model request contains invalid parameters.",
        ) from exc

    except APIStatusError as exc:
        retryable = (
            exc.status_code in {408, 409, 429}
            or exc.status_code >= 500
        )

        raise LLMError(
            error_type="model_http_error",
            message=(
                f"Model service returned HTTP {exc.status_code}."
            ),
            retryable=retryable,
        ) from exc

    except APIError as exc:
        raise LLMError(
            error_type="model_api_error",
            message="Unexpected model API error.",
        ) from exc

    # Validate the response structure
    if not response.choices:
        raise LLMError(
            error_type="empty_model_response",
            message="The model returned no choices.",
        )

    return response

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
    response = request_completion(
    messages=messages,
    )
    # Extract the model's reply
    answer = response.choices[0].message.content

    if not (answer or "").strip():
        raise LLMError(
            error_type="empty_model_response",
            message="The model returned an empty response.",
        )
    return answer

def chat_with_tools(
    messages: list[dict],
    allow_tools: bool = True,
):
    # Define available tools
    tools = [
        SEARCH_EVIDENCE_TOOL,
        LIST_SKILLS_TOOL,
        LOAD_SKILL_TOOL,
        SEARCH_MEMORIES_TOOL,
    ]

    # Send request through the unified model interface
    response = request_completion(
        messages=messages,
        tools=tools,
        tool_choice="auto" if allow_tools else "none",
        extra_body={
            "thinking": {
                "type": "disabled",
            }
        },
    )
    # Extract the assistant message
    message = response.choices[0].message
    # Validate the assistant message
    if not (message.content or "").strip() and not message.tool_calls:
        raise LLMError(
            error_type="empty_model_response",
            message=(
                "The model returned neither content "
                "nor tool calls."
            ),
        )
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

                # Print tool-specific results
                if tool_name == "search_evidence":
                    for item in results:
                        print("Title:", item["title"])
                        print("Score:", item["score"])
                        print("Text:", item["text"][:200])
                        print("-" * 50)

                elif tool_name == "search_memories":
                    for item in results:
                        print("Score:", item["score"])
                        print("Content:", item["content"][:200])
                        print("-" * 50)

                elif tool_name == "list_skills":
                    for item in results:
                        print("Skill:", item["name"])

                elif tool_name == "load_skill":
                    print("Loaded skill:", results["name"])

    else:
        print("Model answer:", message.content)
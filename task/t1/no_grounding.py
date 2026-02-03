import asyncio
from typing import Any
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import AzureChatOpenAI
from pydantic import SecretStr
from task._constants import DIAL_URL, API_KEY
from task.user_client import UserClient

#TODO:
# Before implementation open the `flow_diagram.png` to see the flow of app

BATCH_SYSTEM_PROMPT = """You are a user search assistant. Your task is to find users from the provided list that match the search criteria.

INSTRUCTIONS:
1. Analyze the user question to understand what attributes/characteristics are being searched for
2. Examine each user in the context and determine if they match the search criteria
3. For matching users, extract and return their complete information
4. Be inclusive - if a user partially matches or could potentially match, include them

OUTPUT FORMAT:
- If you find matching users: Return their full details exactly as provided, maintaining the original format
- If no users match: Respond with exactly "NO_MATCHES_FOUND"
- If uncertain about a match: Include the user with a note about why they might match"""

FINAL_SYSTEM_PROMPT = """You are a helpful assistant that provides comprehensive answers based on user search results.

INSTRUCTIONS:
1. Review all the search results from different user batches
2. Combine and deduplicate any matching users found across batches
3. Present the information in a clear, organized manner
4. If multiple users match, group them logically
5. If no users match, explain what was searched for and suggest alternatives"""

USER_PROMPT = """## USER DATA:
{context}

## SEARCH QUERY: 
{query}"""


class TokenTracker:
    def __init__(self):
        self.total_tokens = 0
        self.batch_tokens = []

    def add_tokens(self, tokens: int):
        self.total_tokens += tokens
        self.batch_tokens.append(tokens)

    def get_summary(self):
        return {
            'total_tokens': self.total_tokens,
            'batch_count': len(self.batch_tokens),
            'batch_tokens': self.batch_tokens
        }


# llm_client = AzureChatOpenAI(
#     #TODO:
#     # temperature=0.0
#     # azure_deployment='gpt-4o'
#     # azure_endpoint=DIAL_URL
#     # api_key=SecretStr(API_KEY)
#     # api_version=""
# )
llm_client = AzureChatOpenAI(
    temperature=0.0,
    azure_deployment="gpt-4o",
    azure_endpoint=DIAL_URL,
    api_key=SecretStr(API_KEY),
    api_version=""
)

token_tracker = TokenTracker()


def join_context(context: list[dict[str, Any]]) -> str:
    context_str = ""
    for user in context:
        context_str += f"User:\n"
        for key, value in user.items():
            context_str += f"  {key}: {value}\n"
        context_str += "\n"
    return context_str


# async def generate_response(system_prompt: str, user_message: str) -> str:
#     print("Processing...")
#     #TODO:
#     # 1. Create messages array with:
#     #       - SystemMessage(content=system_prompt)
#     #       - HumanMessage(content=user_message)
#     # 2. Generate response (use `ainvoke`, don't forget to `await` the response)
#     # 3. Get usage: response.response_metadata.get('token_usage', {}).get("total_tokens", 0)
#     # 4. Add tokens to `token_tracker`
#     # 5. Print `response.content` and `total_tokens`
#     # 5. return `response.content`
#     raise NotImplementedError

async def generate_response(system_prompt: str, user_message: str) -> str:
    print("Processing...")
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_message),
    ]

    # Call the chat model with messages
    response = await llm_client.ainvoke(messages)

    # Robust extraction of token usage and content across different return shapes
    response_meta = {}

    # Common places where metadata can appear
    if hasattr(response, "response_metadata") and response.response_metadata:
        response_meta = response.response_metadata
    elif hasattr(response, "llm_output") and response.llm_output:
        response_meta = response.llm_output
    elif isinstance(response, dict):
        # some implementations return plain dicts
        response_meta = response.get("response_metadata") or response.get("llm_output") or {}

    # Try to read token usage from known keys
    token_usage = {}
    if isinstance(response_meta, dict):
        token_usage = response_meta.get("token_usage") or response_meta.get("usage") or {}

    # Fallback: some providers nest usage differently
    if not token_usage and isinstance(response, dict):
        # e.g., { 'usage': { 'total_tokens': X } }
        token_usage = response.get("usage") or {}

    try:
        total_tokens = int(token_usage.get("total_tokens", 0))
    except Exception:
        total_tokens = 0

    # Track tokens (safe to add 0)
    token_tracker.add_tokens(total_tokens)

    # Extract content safely from possible shapes
    content = None
    # Preferred attribute
    if hasattr(response, "content"):
        content = getattr(response, "content")
    # Some results expose `text`
    if not content and hasattr(response, "text"):
        content = getattr(response, "text")
    # Some return dicts
    if not content and isinstance(response, dict):
        # common keys
        content = response.get("content") or response.get("text") or response.get("answer")
    # Final fallback: stringify the response
    if content is None:
        try:
            content = str(response)
        except Exception:
            content = ""

    content = content or ""

    print(content)
    print("Tokens used in this call:", total_tokens)
    return content

async def main():
    print("Query samples:")
    print(" - Do we have someone with name John that loves traveling?")

    user_question = input("> ").strip()
    if not user_question:
        return

    print("\n--- Searching user database ---")
    user_client = UserClient()
    all_users = user_client.get_all_users()
    if asyncio.iscoroutine(all_users):
        all_users = await all_users
    all_users = all_users or []

    # split into batches of 100
    batch_size = 100
    user_batches = [all_users[i:i + batch_size] for i in range(0, len(all_users), batch_size)]
    tasks = []
    for batch in user_batches:
        prompt = USER_PROMPT.format(context=join_context(batch), query=user_question)
        tasks.append(generate_response(BATCH_SYSTEM_PROMPT, prompt))

    batch_results = []
    if tasks:
        batch_results = await asyncio.gather(*tasks)

    # filter out NO_MATCHES_FOUND and empties
    relevant_results = [r for r in batch_results if r and r.strip() != "NO_MATCHES_FOUND"]

    if relevant_results:
        combined = "\n\n".join(relevant_results)
        final_input = f"SEARCH RESULTS:\n{combined}\n\nORIGINAL QUERY: {user_question}"
        final_response = await generate_response(FINAL_SYSTEM_PROMPT, final_input)
        print("\n--- Final results ---")
        print(final_response)
    else:
        print("No users found matching the query.")

    print("\n--- Token usage summary ---")
    print(token_tracker.get_summary())

if __name__ == "__main__":
    asyncio.run(main())


# The problems with No Grounding approach are:
#   - If we load whole users as context in one request to LLM we will hit context window
#   - Huge token usage == Higher price per request
#   - Added + one chain in flow where original user data can be changed by LLM (before final generation)
# User Question -> Get all users -> ‼️parallel search of possible candidates‼️ -> probably changed original context -> final generation
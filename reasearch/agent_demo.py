
import os
import requests

from dotenv import load_dotenv
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_community.tools import TavilySearchResults


# ============================================================
# 1. ENVIRONMENT CONFIGURATION
# ============================================================

# Load API credentials from the .env file.
load_dotenv()

# Check that the required API keys are available.
required_keys = [
    "GROQ_API_KEY",
    "TAVILY_API_KEY",
    "WEATHERSTACK_API_KEY"
]

missing_keys = [
    key for key in required_keys
    if not os.getenv(key)
]

if missing_keys:
    raise ValueError(
        f"Missing API keys in .env file: {', '.join(missing_keys)}"
    )


# ============================================================
# 2. INITIALIZE THE LANGUAGE MODEL
# ============================================================

# Groq provides the language model used by our agent.
# The LLM makes decisions about which tools to call.
llm = ChatGroq(
    model="openai/gpt-oss-20b"
)


# ============================================================
# 3. INITIALIZE THE WEB SEARCH TOOL
# ============================================================

# Tavily enables the agent to search the internet.
# It is useful for current news and general web research.
search_tool = TavilySearchResults(
    max_results=2
)


# ============================================================
# 4. CREATE A CUSTOM WEATHER TOOL
# ============================================================

# The @tool decorator converts a Python function
# into a LangChain tool that an agent can invoke.
@tool
def get_weather_data(city: str) -> str:
    """
    Fetch current weather information for a specified city
    using the Weatherstack API.
    """

    # Retrieve the API key from environment variables.
    api_key = os.getenv("WEATHERSTACK_API_KEY")

    if not api_key:
        return "Weatherstack API key is missing."

    # Weatherstack current-weather API endpoint.
    url = "https://api.weatherstack.com/current"

    try:
        # Send an HTTP GET request to the external API.
        response = requests.get(
            url,
            params={
                "access_key": api_key,
                "query": city,
                "units": "m"
            },
            timeout=10
        )

        # Convert the API response into a Python dictionary.
        data = response.json()

        # Handle API-specific errors, such as invalid credentials.
        if "error" in data:
            error = data["error"]
            return (
                f"Weather API error {error.get('code')}: "
                f"{error.get('info', 'Unknown error')}"
            )

        # Check for HTTP errors.
        response.raise_for_status()

        # Extract the current weather information.
        current = data.get("current")

        if not current:
            return f"Could not retrieve weather information for {city}."

        # Extract weather descriptions safely.
        descriptions = (
            current.get("weather_descriptions") or ["Unknown"]
        )

        # Format the weather information into readable text.
        return (
            f"City: {city}\n"
            f"Temperature: {current.get('temperature')} °C\n"
            f"Weather: {descriptions[0]}\n"
            f"Humidity: {current.get('humidity')}%"
        )

    except requests.RequestException:
        return "Unable to connect to the Weatherstack API."

    except (ValueError, KeyError):
        return "Could not process the weather API response."


# ============================================================
# 5. REGISTER AVAILABLE TOOLS
# ============================================================

# Register all tools that the agent can use.
tools = [
    search_tool,
    get_weather_data
]


# ============================================================
# 6. CREATE THE AI AGENT
# ============================================================

# create_agent connects the language model with the available tools.
# The system prompt guides the agent's tool-selection behavior.
search_agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="""
    You are a helpful AI research assistant.

    Instructions:
    - Use Tavily for general web searches and current news.
    - Use get_weather_data for current weather information.
    - Do not use Tavily as a replacement for the weather tool.
    - If a tool fails, clearly explain the failure.
    - Never invent weather information.

    """,

    # Enable detailed execution logs for debugging.
    debug=True
)


# ============================================================
# 7. RUN THE AGENT
# ============================================================

def main():

    # Get a question from the user.
    user_question = input("\nAsk the AI agent: ").strip()

    if not user_question:
        print("Please enter a question.")
        return

    # Send the user question to the agent.
    # The agent decides whether to answer directly or call a tool.
    result = search_agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": user_question
            }
        ]
    })

    # Extract and display the final response.
    print("\n===== FINAL ANSWER =====")
    print(result["messages"][-1].content)


# Execute the application when this file is run directly.
if __name__ == "__main__":
    main()


import os
from pathlib import Path
import requests
import streamlit as st

from dotenv import load_dotenv
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch


# ============================================================
# 1. STREAMLIT PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Agentic AI Assistant",
    page_icon="🌦️",
    layout="centered"
)

st.title("🤖 Agentic AI Assistant")
st.markdown("Web Search + Weather AI Agent using LangChain")

st.caption("Powered by Groq, LangChain, Tavily and Weatherstack")


# ============================================================
# 2. ENVIRONMENT CONFIGURATION
# ============================================================

# Load the .env file from the same directory as this script.
env_path = Path(__file__).resolve().parent / ".env"

load_dotenv(
    dotenv_path=env_path,
    override=True
)

weatherstack_key = os.getenv(
    "WEATHERSTACK_API_KEY", ""
).strip()

st.write("Environment file exists:", env_path.is_file())
st.write("Weatherstack key loaded:", bool(weatherstack_key))

# Verify that all required API keys are available.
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
    st.error(
        f"Missing API keys in .env: {', '.join(missing_keys)}"
    )
    st.stop()


# ============================================================
# 3. CREATE A CUSTOM WEATHER TOOL
# ============================================================

# The @tool decorator converts a regular Python function
# into a LangChain tool that an agent can invoke.

@tool
def get_weather_data(city: str) -> str:
    """
    Fetch current weather information for a specified city
    using the Weatherstack API.
    """

    api_key = os.getenv("WEATHERSTACK_API_KEY")

    if not api_key:
        return "Weatherstack API key is missing."

    url = "https://api.weatherstack.com/current"

    try:
        # Send an HTTP GET request to Weatherstack.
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

        # Handle API-specific errors.
        if "error" in data:
            error = data["error"]

            return (
                f"Weather API error {error.get('code')}: "
                f"{error.get('info', 'Unknown error')}"
            )

        # Check for HTTP errors.
        response.raise_for_status()

        # Extract current weather information.
        current = data.get("current")

        if not current:
            return f"Could not retrieve weather for {city}."

        descriptions = (
            current.get("weather_descriptions") or ["Unknown"]
        )

        # Format the weather information.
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
# 4. INITIALIZE THE AI AGENT
# ============================================================

# Cache the agent so Streamlit does not recreate the model
# and tools every time the application reruns.

@st.cache_resource
def build_agent():

    # Initialize the Groq language model.
    llm = ChatGroq(
        model="openai/gpt-oss-20b"
    )

    # Initialize Tavily web search.
    search_tool = TavilySearch(
        max_results=2
    )

    # Register all available tools.
    tools = [
        search_tool,
        get_weather_data
    ]

    # Create the modern LangChain agent.
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt="""
        You are a helpful AI research assistant.

        Instructions:

        1. Use Tavily for general web searches and current news.

        2. Always use get_weather_data for current weather
           information.

        3. Do not use Tavily as a replacement for the
           custom weather tool.

        4. If the weather tool fails, clearly explain
           the error instead of inventing weather information.

        5. When a user asks for weather in a city that
           can be identified from the question, pass that
           city to get_weather_data.

        """,

        # Enable detailed agent execution logs.
        debug=True
    )

    return agent


# Build or retrieve the cached agent.
search_agent = build_agent()


# ============================================================
# 5. STREAMLIT USER INPUT
# ============================================================

# A form prevents the app from processing requests
# every time the user changes the text input.

with st.form("agent_form"):

    user_query = st.text_input(
        "Enter your query",
        placeholder="Example: Find the capital of Germany and its weather"
    )

    submitted = st.form_submit_button(
        "Run Agent",
        type="primary"
    )


# ============================================================
# 6. RUN THE AGENT
# ============================================================

if submitted:

    if not user_query.strip():

        st.warning("Please enter a query.")

    else:

        # Clear the previous response before a new request.
        st.session_state.pop("last_response", None)
        st.session_state.pop("last_messages", None)

        try:

            # Display a loading indicator during execution.
            with st.spinner("Agent is thinking..."):

                # Invoke the modern LangChain agent.
                result = search_agent.invoke({
                    "messages": [
                        {
                            "role": "user",
                            "content": user_query.strip()
                        }
                    ]
                })

            # Extract the final AI response.
            final_message = result["messages"][-1]
            final_response = final_message.content

            # Store the answer and execution messages.
            st.session_state["last_response"] = final_response
            st.session_state["last_messages"] = result["messages"]

        except Exception as e:

            st.error(
                f"Agent execution failed: {type(e).__name__}. "
                "Check the terminal for details."
            )


# ============================================================
# 7. DISPLAY THE FINAL RESPONSE
# ============================================================

if st.session_state.get("last_response"):

    st.success("Response generated successfully!")

    st.markdown("### Final Response")

    st.markdown(
        st.session_state["last_response"]
    )


# ============================================================
# 8. DISPLAY AGENT EXECUTION TRACE
# ============================================================

# Display observable tool calls and their results.
# Detailed debug logs also appear in the terminal.

if st.session_state.get("last_messages"):

    with st.expander("🔍 View Agent Execution Trace"):

        messages = st.session_state["last_messages"]

        tool_used = False

        for message in messages:

            # Display the tools selected by the language model.
            tool_calls = getattr(message, "tool_calls", []) or []

            for call in tool_calls:

                tool_used = True

                st.markdown(
                    f"**Tool selected:** `{call['name']}`"
                )

                st.json(call.get("args", {}))

            # Display the results returned by the tools.
            if getattr(message, "type", None) == "tool":

                tool_used = True

                st.markdown(
                    f"**Tool result:** `{message.name}`"
                )

                st.code(str(message.content))

        if not tool_used:

            st.info(
                "The agent answered without calling any tools."
            )

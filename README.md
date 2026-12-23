<<<<<<< HEAD
# Langchain-Agent
=======
# LangChain AI Agent with Custom Tools

## Overview

This project demonstrates the development of a tool-enabled AI agent using LangChain. The agent uses a Groq-hosted language model and can interact with external services through custom and built-in tools.

## Features

- **LLM Integration:** Uses Groq to power the language model.
- **Web Search:** Integrates Tavily to retrieve information from the internet.
- **Custom Weather Tool:** Implements a Python function using the Weatherstack API to retrieve current weather information for a specified city.
- **Tool Calling:** Allows the agent to select and execute tools based on user requests.
- **Agent Execution:** Uses LangChain's `create_agent()` interface to coordinate the model and available tools.

## Technologies Used

Python, LangChain, Groq, Tavily Search API, Weatherstack API, Requests, and Python Dotenv.

## Key Concepts Learned

- AI agents and the ReAct design pattern
- LLM tool calling
- Custom tool development using the `@tool` decorator
- External API integration
- Environment variable management
- Agent execution and debugging

## Setup

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install dependencies using `pip install -r requirements.txt`.
4. Create a `.env` file with your API credentials:
   - `GROQ_API_KEY`
   - `TAVILY_API_KEY`
   - `WEATHERSTACK_API_KEY`
5. Run the notebook or Python script.

**Note:** API keys are required and must be obtained independently. Never commit your `.env` file.
>>>>>>> 3c1f2d1 (Update LangChain agent with custom weather tool)

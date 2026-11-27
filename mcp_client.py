import os
import sys
import certifi
from pathlib import Path
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_groq import ChatGroq

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
VENV_PYTHON = str(BASE_DIR / ".venv" / "Scripts" / "python.exe")
PYTHON_CMD = VENV_PYTHON if Path(VENV_PYTHON).exists() else sys.executable
TRAVEL_SERVER = str(BASE_DIR / "travel_mcp_server.py")

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
AVIATION_STACK_API_KEY = os.getenv("AVIATIONSTACK_API_KEY")
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=GROQ_API_KEY
)


# Single MCP server for flights, hotels, and weather
client = MultiServerMCPClient(
    {
        "travel": {
            "transport": "stdio",
            "command": PYTHON_CMD,
            "args": [TRAVEL_SERVER],
            "env": {
                "AVIATIONSTACK_API_KEY": AVIATION_STACK_API_KEY or "",
                "AVIATION_STACK_API_KEY": AVIATION_STACK_API_KEY or "",
                "TAVILY_API_KEY": TAVILY_API_KEY or "",
                "OPENWEATHER_API_KEY": OPENWEATHER_API_KEY or "",
            },
        },
    }
)


_tools_by_name = None


async def get_tools_by_name():
    global _tools_by_name
    if _tools_by_name is not None:
        return _tools_by_name

    tools = await client.get_tools()
    _tools_by_name = {tool.name: tool for tool in tools}

    print("\nAvailable MCP Tools:")
    for name in sorted(_tools_by_name):
        print(f"  - {name}")

    return _tools_by_name


async def get_all_tools():
    tools = await get_tools_by_name()
    print("\nAvailable MCP Tools:\n")
    for name in sorted(tools):
        print(name)
    return tools


async def _get_tool(name: str, aliases: list[str] | None = None):
    tools = await get_tools_by_name()
    candidates = [name, *(aliases or [])]
    for candidate in candidates:
        if candidate in tools:
            return tools[candidate]
    available = ", ".join(sorted(tools))
    raise ValueError(f"MCP tool '{name}' not found. Available: {available}")


###################################
# Hotels (Tavily)
###################################


async def tavily_mcp_search(query: str):
    tool = await _get_tool("tavily_search")
    return await tool.ainvoke({"query": query})


###################################
# Flights
###################################


async def aviation_mcp_call(tool_name: str, tool_args: dict | None = None):
    tool = await _get_tool(tool_name)
    return await tool.ainvoke(tool_args or {})


async def flight_mcp_search(query: str, limit: int = 10):
    return await aviation_mcp_call(
        "search_live_flights",
        {"query": query, "limit": limit},
    )


###################################
# Weather
###################################


async def weather_mcp_search(city: str):
    tool = await _get_tool("get_current_weather")
    return await tool.ainvoke({"city": city})


async def forecast_mcp_search(city: str):
    tool = await _get_tool("get_forecast")
    return await tool.ainvoke({"city": city})


###################################
# Destination Extractor
###################################


def extract_destination(query: str):
    prompt = f"""
    Extract only the destination city or country.

    Query:
    {query}

    Return only destination name.
    """
    response = llm.invoke(prompt)
    return response.content.strip()

"""
Unified Travel MCP server: flights, hotels (Tavily), and weather.
"""

from mcp.server.fastmcp import FastMCP
import os
import sys
import requests
from pathlib import Path
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tools.flight_tool import parse_route, format_flight  # noqa: E402

mcp = FastMCP("Travel MCP Server")

AVIATIONSTACK_API_KEY = os.getenv("AVIATIONSTACK_API_KEY") or os.getenv("AVIATION_STACK_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
FLIGHTS_URL = "https://api.apilayer.net/aviationstack/v1/flights"


###################################
# Flights
###################################


@mcp.tool()
def search_live_flights(
    query: str = "",
    dep_iata: str = "",
    arr_iata: str = "",
    limit: int = 10,
):
    """
    Search live/real-time flights via AviationStack (APILayer).
    Pass a natural-language query and/or explicit IATA codes.
    """
    if not AVIATIONSTACK_API_KEY:
        return {"error": "AVIATIONSTACK_API_KEY is missing. Add it to your .env file."}

    resolved_dep = dep_iata.strip().upper() or None
    resolved_arr = arr_iata.strip().upper() or None

    if query and not resolved_dep and not resolved_arr:
        resolved_dep, resolved_arr = parse_route(query)

    params = {
        "access_key": AVIATIONSTACK_API_KEY,
        "limit": min(max(limit, 1), 100),
    }
    if resolved_dep:
        params["dep_iata"] = resolved_dep
    if resolved_arr:
        params["arr_iata"] = resolved_arr

    try:
        response = requests.get(FLIGHTS_URL, params=params, timeout=30)
        data = response.json()
    except requests.exceptions.RequestException as e:
        return {"error": f"Flight API request failed: {e}"}
    except ValueError:
        return {"error": "Flight API returned invalid JSON."}

    if isinstance(data, dict) and "error" in data:
        error = data["error"]
        return {
            "error": {
                "code": error.get("code", "Unknown"),
                "message": error.get("message", "Unknown error"),
            }
        }

    flight_data = data.get("data", []) if isinstance(data, dict) else []
    if not flight_data:
        route_text = ""
        if resolved_dep and resolved_arr:
            route_text = f" for route {resolved_dep} to {resolved_arr}"
        elif resolved_dep:
            route_text = f" from {resolved_dep}"
        elif resolved_arr:
            route_text = f" to {resolved_arr}"
        return {
            "message": (
                f"No live flight data found{route_text}. "
                "AviationStack Free plan provides live status data, not ticket prices."
            ),
            "dep_iata": resolved_dep,
            "arr_iata": resolved_arr,
            "flights": [],
        }

    if resolved_dep and resolved_arr:
        route_info = f"Live flights from {resolved_dep} to {resolved_arr}"
    elif resolved_dep:
        route_info = f"Live flights from {resolved_dep}"
    elif resolved_arr:
        route_info = f"Live flights to {resolved_arr}"
    else:
        route_info = "Global live flights"

    formatted = [format_flight(flight) for flight in flight_data[:limit]]
    return {
        "route_info": route_info,
        "dep_iata": resolved_dep,
        "arr_iata": resolved_arr,
        "count": len(formatted),
        "flights_text": f"{route_info}\n\n" + "\n\n---\n\n".join(formatted),
    }


###################################
# Hotels (Tavily search)
###################################


@mcp.tool()
def tavily_search(query: str, max_results: int = 5):
    """
    Search the web for hotel and travel info via Tavily.
    """
    if not TAVILY_API_KEY:
        return {"error": "TAVILY_API_KEY is missing. Add it to your .env file."}

    try:
        client = TavilyClient(api_key=TAVILY_API_KEY)
        response = client.search(query=query, max_results=max_results)
    except Exception as e:
        return {"error": f"Tavily search failed: {e}"}

    results = []
    for i, r in enumerate(response.get("results", []), 1):
        title = r.get("title", "Unknown")
        url = r.get("url", "")
        snippet = (r.get("content") or "").strip()
        if len(snippet) > 300:
            snippet = snippet[:300].rsplit(" ", 1)[0] + "..."
        results.append(f"{i}. **{title}**\n   {url}\n   {snippet}")

    return {
        "query": query,
        "results_text": "\n\n".join(results) if results else "No hotel/search results found.",
        "results": response.get("results", []),
    }


###################################
# Weather
###################################


@mcp.tool()
def get_current_weather(city: str):
    """Get current weather for a city via OpenWeatherMap."""
    if not OPENWEATHER_API_KEY:
        return {"error": "OPENWEATHER_API_KEY is missing. Add it to your .env file."}

    response = requests.get(
        "https://api.openweathermap.org/data/2.5/weather",
        params={
            "q": city,
            "appid": OPENWEATHER_API_KEY,
            "units": "metric",
        },
        timeout=30,
    )
    data = response.json()

    if response.status_code != 200:
        return data

    return {
        "city": data["name"],
        "temperature_c": data["main"]["temp"],
        "feels_like_c": data["main"]["feels_like"],
        "humidity": data["main"]["humidity"],
        "condition": data["weather"][0]["description"],
        "wind_speed": data["wind"]["speed"],
    }


@mcp.tool()
def get_forecast(city: str):
    """Get a short weather forecast for a city via OpenWeatherMap."""
    if not OPENWEATHER_API_KEY:
        return {"error": "OPENWEATHER_API_KEY is missing. Add it to your .env file."}

    response = requests.get(
        "https://api.openweathermap.org/data/2.5/forecast",
        params={
            "q": city,
            "appid": OPENWEATHER_API_KEY,
            "units": "metric",
        },
        timeout=30,
    )
    data = response.json()

    if response.status_code != 200:
        return data

    forecast = []
    for item in data.get("list", [])[:5]:
        forecast.append(
            {
                "datetime": item["dt_txt"],
                "temperature": item["main"]["temp"],
                "weather": item["weather"][0]["description"],
            }
        )

    return {
        "city": city,
        "forecast": forecast,
    }


if __name__ == "__main__":
    mcp.run()

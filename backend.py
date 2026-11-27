import os 
import certifi
from dotenv import load_dotenv

load_dotenv()

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

from typing import TypedDict, Annotated, Any
import json
import operator
import uuid
import asyncio
import psycopg
from psycopg.rows import dict_row

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)
from langchain_groq import ChatGroq
from mcp_client import (
    tavily_mcp_search,
    flight_mcp_search,
    extract_destination,
    forecast_mcp_search,
    weather_mcp_search,
)


def get_database_url():
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise ValueError(
            "DATABASE_URL is missing. Please add your local PostgreSQL URL to .env "
            "(e.g. postgresql://postgres:password@localhost:5432/travel_db)"
        )

    return database_url


GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing. Please add it to your .env file.")


def to_plain_text(value: Any) -> str:
    """
    Normalize MCP / LangChain payloads into plain text.
    Handles:
      - str
      - [{"type":"text","text":"..."}]
      - {"results_text": "..."} / {"flights_text": "..."} / {"text": "..."}
    """
    if value is None:
        return ""

    if isinstance(value, str):
        text = value.strip()
        # Sometimes tool output is a JSON string of content blocks
        if text.startswith("[") or text.startswith("{"):
            try:
                return to_plain_text(json.loads(text))
            except Exception:
                return text
        return text

    if isinstance(value, list):
        parts = []
        for item in value:
            parts.append(to_plain_text(item))
        return "\n".join(p for p in parts if p).strip()

    if isinstance(value, dict):
        for key in ("results_text", "flights_text", "text", "content", "message"):
            if key in value and value[key]:
                return to_plain_text(value[key])
        if "error" in value:
            return to_plain_text(value["error"])
        try:
            return json.dumps(value, ensure_ascii=False, indent=2)
        except Exception:
            return str(value)

    return str(value).strip()


def clip_text(value, max_chars: int = 1500) -> str:
    """Keep LLM prompts under Groq TPM limits."""
    text = to_plain_text(value)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


# =========================
# LLM
# =========================

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=GROQ_API_KEY,
    max_tokens=4096,
)


# =========================
# State
# =========================

class TravelState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str
    flight_results: str
    hotel_results: str
    itinerary: str
    llm_calls: Annotated[int, operator.add]
    weather_results: str


# =========================
# Flight Agent
# =========================

# def flight_agent(state: TravelState):
#     query = state["user_query"]
#     flight_data = search_flights(query)

#     return {
#         "flight_results": flight_data,
#         "messages": [
#             AIMessage(content="Flight results fetched.")
#         ],
#         "llm_calls": state.get("llm_calls", 0) + 1
#     }




# Flight Tool Router Prompt
FLIGHT_AGENT_PROMPT = """
You are a travel flight expert.

User Query:
{query}

Live Flight MCP Results (AviationStack / APILayer):
{flight_api_data}

Using the live results above, generate:

1. Likely departure airport
2. Likely arrival airport
3. Airlines / flights found for this route
4. Typical flight duration
5. Estimated airfare range (note: API does not provide ticket prices)
6. Peak season pricing warning
7. Booking advice

Return concise travel guidance. If live data is sparse, say so and still give useful guidance.
"""


# Flight Agent
def flight_agent(state: TravelState):
    print("\nINSIDE FLIGHT AGENT\n")

    query = state["user_query"]

    try:
        live_flights = to_plain_text(asyncio.run(flight_mcp_search(query, limit=5)))
        print("\nLIVE FLIGHTS (MCP):", live_flights[:500])

        prompt = FLIGHT_AGENT_PROMPT.format(
            query=query,
            flight_api_data=clip_text(live_flights, 2000),
        )

        response = llm.invoke([
            SystemMessage(
                content="You are an expert travel flight planner. Keep the answer under 400 words."
            ),
            HumanMessage(content=prompt)
        ])

        flight_data = clip_text(to_plain_text(response.content), 2000)

    except Exception as e:
        flight_data = f"Flight information unavailable: {str(e)}"
        print("\nFLIGHT AGENT ERROR:", e)

    return {
        "flight_results": flight_data,
        "messages": [
            AIMessage(
                content="Flight recommendations generated"
            )
        ],
        "llm_calls": 1
    }


# =========================
# Hotel Agent
# =========================

def hotel_agent(state: TravelState):
    print("\nINSIDE HOTEL AGENT\n")
    query = f"Best hotels for {state['user_query']}"

    try:
        hotel_results = clip_text(
            to_plain_text(asyncio.run(tavily_mcp_search(query))),
            2500,
        )
        print("\nHOTEL RESULTS (MCP):", hotel_results[:500])
    except Exception as e:
        hotel_results = f"Hotel information unavailable: {str(e)}"
        print("\nHOTEL AGENT ERROR:", e)

    return {
        "hotel_results": hotel_results,
        "messages": [
            AIMessage(content="Hotel information fetched.")
        ],
        "llm_calls": 1
    }


# =========================
# Weather Agent
# =========================

def weather_agent(state: TravelState):
    print("\nINSIDE WEATHER AGENT\n")

    try:
        city = extract_destination(state["user_query"])
        print("\nDESTINATION:", city)

        weather_data = to_plain_text(asyncio.run(weather_mcp_search(city)))
        forecast_data = to_plain_text(asyncio.run(forecast_mcp_search(city)))
        print("\nWEATHER (MCP):", weather_data[:300])

        weather_results = clip_text(
            f"Current Weather:\n{weather_data}\n\nForecast:\n{forecast_data}",
            1500,
        )
    except Exception as e:
        weather_results = f"Weather information unavailable: {str(e)}"
        print("\nWEATHER AGENT ERROR:", e)

    return {
        "weather_results": weather_results,
        "messages": [
            AIMessage(
                content="Weather information fetched"
            )
        ]
    }




# =========================
# Itinerary Agent
# =========================

def itinerary_agent(state: TravelState):
    prompt = f"""
Create a complete travel itinerary.

User Query:
{clip_text(state['user_query'], 500)}

Flight Results:
{clip_text(state['flight_results'], 1200)}

Hotel Results:
{clip_text(state['hotel_results'], 1200)}

Weather Results:
{clip_text(state['weather_results'], 800)}

Make the itinerary practical, budget-aware, and easy to follow.
Keep it concise (aim under 600 words).
"""

    response = llm.invoke([
        SystemMessage(content="You are an expert travel planner. Be concise."),
        HumanMessage(content=prompt)
    ])
    itinerary = to_plain_text(response.content)

    return {
        "itinerary": itinerary,
        "messages": [AIMessage(content=itinerary)],
        "llm_calls": 1
    }


# =========================
# Final Response Agent
# =========================

def final_agent(state: TravelState):
    # Prefer the synthesized itinerary; only pass short summaries of raw agent outputs
    # so we stay under Groq's 8k TPM limit for this model.
    final_prompt = f"""
Generate the final travel response for the user.

User Request:
{clip_text(state['user_query'], 500)}

Flight summary:
{clip_text(state['flight_results'], 700)}

Hotel summary:
{clip_text(state['hotel_results'], 700)}

Weather summary:
{clip_text(state['weather_results'], 500)}

Itinerary draft:
{clip_text(state['itinerary'], 2000)}

Format with these sections:
1. Trip Summary
2. Flight Information
3. Hotel Suggestions
4. Weather Information
5. Day-by-Day Itinerary
6. Estimated Budget
7. Final Recommendations

Rules:
- Be clear and practical.
- Do not repeat large blocks of raw data.
- Mention live flight API may not include ticket prices.
- Include brief weather-based advice.
"""

    response = llm.invoke([
        SystemMessage(
            content=(
                "You are a professional AI travel booking assistant. "
                "Write clean markdown only — no JSON, no content-block wrappers. "
                "Keep the full answer under 900 words and finish all sections."
            )
        ),
        HumanMessage(content=final_prompt)
    ])
    final_text = to_plain_text(response.content)

    return {
        "messages": [AIMessage(content=final_text)],
        "llm_calls": 1
    }


# =========================
# Build Graph
# =========================

graph = StateGraph(TravelState)

graph.add_node("flight_agent", flight_agent)
graph.add_node("hotel_agent", hotel_agent)
graph.add_node("weather_agent", weather_agent)
graph.add_node("itinerary_agent", itinerary_agent)
graph.add_node("final_agent", final_agent)

# Research agents run in parallel, then join into itinerary → final
graph.add_edge(START, "flight_agent")
graph.add_edge(START, "hotel_agent")
graph.add_edge(START, "weather_agent")
graph.add_edge("flight_agent", "itinerary_agent")
graph.add_edge("hotel_agent", "itinerary_agent")
graph.add_edge("weather_agent", "itinerary_agent")
graph.add_edge("itinerary_agent", "final_agent")
graph.add_edge("final_agent", END)


# =========================
# PostgreSQL Checkpointer
# =========================
DATABASE_URL = get_database_url()

_conn = psycopg.connect(
    DATABASE_URL,
    autocommit=True,
    row_factory=dict_row
)

checkpointer = PostgresSaver(_conn)
checkpointer.setup()

travel_graph = graph.compile(checkpointer=checkpointer)



# =========================
# Function for FastAPI
# =========================

def run_travel_agent(user_input: str, thread_id: str | None = None):
    if not thread_id:
        thread_id = f"user_{uuid.uuid4().hex}"

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    result = travel_graph.invoke(
        {
            "messages": [
                HumanMessage(content=user_input)
            ],
            "user_query": user_input,
            "flight_results": "",
            "hotel_results": "",
            "weather_results": "",
            "itinerary": "",
            "llm_calls": 0
        },
        config=config
    )

    final_answer = to_plain_text(result["messages"][-1].content)

    return {
        "thread_id": thread_id,
        "answer": final_answer,
        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "weather_results": result.get("weather_results", ""),
        "itinerary": result.get("itinerary", ""),
        "llm_calls": result.get("llm_calls", 0),
    }

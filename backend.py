"""Trip Compass backend: tools, worker agents and the trip-planning pipeline."""
import json
import math
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from dotenv import load_dotenv
from groq import Groq

load_dotenv()
MODEL_NAME = "openai/gpt-oss-120b"
HOME_CITY = "Karachi"


# ---------------------------------------------------------------- LLM helpers
@lru_cache(maxsize=1)
def _client():
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")
    return Groq(api_key=key)


def chat(messages, attempts=4, **options):
    """Call the model with retries; returns the assistant message."""
    wait, error = 2, None
    for _ in range(attempts):
        try:
            return _client().chat.completions.create(
                model=MODEL_NAME, messages=messages, max_completion_tokens=2500, **options
            ).choices[0].message
        except Exception as exc:
            error = exc
            time.sleep(wait)
            wait *= 2
    raise error


def extract_json(text):
    return json.loads(text[text.find("{"): text.rfind("}") + 1])


def fetch_json(url, query=None, timeout=8):
    if query:
        url += "?" + urlencode(query)
    with urlopen(Request(url, headers={"User-Agent": "trip-compass/1.0"}), timeout=timeout) as r:
        return json.loads(r.read().decode())


# ---------------------------------------------------------------------- tools
OFFLINE_RATES = {"USD": 1, "PKR": 280, "EUR": 0.92, "GBP": 0.79, "AED": 3.67,
                 "SAR": 3.75, "TRY": 34, "THB": 35, "MYR": 4.5}  # per 1 USD


@lru_cache(maxsize=1)
def load_rates():
    try:
        data = fetch_json("https://open.er-api.com/v6/latest/USD")
        if data.get("result") == "success":
            return data["rates"], "live rates"
    except Exception:
        pass
    return OFFLINE_RATES, "offline demo rates"


def exchange(amount, src, dst):
    rates, _ = load_rates()
    src, dst = src.upper(), dst.upper()
    if src not in rates or dst not in rates:
        raise ValueError(f"Unsupported currency: {src} or {dst}")
    return float(amount) * rates[dst] / rates[src]


def convert_currency(amount, from_cur, to_cur):
    value = exchange(amount, from_cur, to_cur)
    return f"{float(amount):,.2f} {from_cur.upper()} = {value:,.2f} {to_cur.upper()} ({load_rates()[1]})"


@lru_cache(maxsize=32)
def _locate(city):
    hit = fetch_json("https://geocoding-api.open-meteo.com/v1/search", {"name": city, "count": 1})["results"][0]
    return hit["latitude"], hit["longitude"], hit["name"], hit.get("country", "")


def get_weather(city, days=3):
    days = min(max(int(days), 1), 14)
    try:
        lat, lon, place, country = _locate(city)
        daily = fetch_json("https://api.open-meteo.com/v1/forecast", {
            "latitude": lat, "longitude": lon, "timezone": "auto", "forecast_days": days,
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max"})["daily"]
    except Exception as exc:
        return f"Weather unavailable for {city} ({exc}). Do not invent values; say it is unknown."
    lines = [f"Forecast for {place}, {country}:"]
    for i, date in enumerate(daily["time"]):
        lines.append(f"Day {i + 1} ({date}): {daily['temperature_2m_min'][i]}-"
                     f"{daily['temperature_2m_max'][i]}°C, rain chance "
                     f"{daily['precipitation_probability_max'][i]}%")
    return "\n".join(lines)


# USD per person: (flight return from Karachi, hotel per room/night, food, transport, activities per day)
CITY_COSTS = {"dubai": (260, 110, 40, 15, 45), "istanbul": (380, 80, 30, 10, 30),
              "bangkok": (330, 55, 20, 8, 25), "london": (650, 170, 55, 20, 40)}
DEFAULT_COSTS = (450, 100, 35, 12, 35)
STYLES = {"budget": (0.9, 0.6), "standard": (1.0, 1.0), "luxury": (2.2, 2.2)}  # (flight x, rest x)


def estimate_trip_costs(destination, days, people, budget_pkr, style="standard"):
    days, people, budget = int(days), int(people), float(budget_pkr)
    style = style.lower()
    if style not in STYLES:
        raise ValueError(f"style must be one of {list(STYLES)}")
    flight, hotel, food, transport, fun = CITY_COSTS.get(destination.strip().lower(), DEFAULT_COSTS)
    fx, ox = STYLES[style]
    rooms, nights = math.ceil(people / 2), max(days - 1, 1)
    usd = {"flights": flight * people * fx, "hotel": hotel * rooms * nights * ox,
           "food": food * people * days * ox, "transport": transport * people * days * ox,
           "activities": fun * people * days * ox}
    pkr = {k: round(exchange(v, "USD", "PKR")) for k, v in usd.items()}
    total = sum(pkr.values())
    return json.dumps({"style": style, "rooms": rooms, "nights": nights, "costs_pkr": pkr,
                       "total_pkr": total, "budget_pkr": round(budget),
                       "remaining_pkr": round(budget - total), "within_budget": total <= budget})


SIGHTS = {
    "dubai": {"indoor": ["Burj Khalifa - At The Top", "Dubai Mall & Fountain Show", "Museum of the Future"],
              "outdoor": ["Jumeirah Beach", "Gold & Spice Souks + Abra ride", "Desert Safari", "Dubai Marina Walk"]},
    "istanbul": {"indoor": ["Hagia Sophia", "Grand Bazaar", "Topkapi Palace", "Blue Mosque"],
                 "outdoor": ["Bosphorus Cruise", "Galata Tower"]},
    "bangkok": {"indoor": ["Jim Thompson House", "Siam Paragon"],
                "outdoor": ["Grand Palace", "Wat Pho", "Chatuchak Market", "Chao Phraya River Boat"]},
    "london": {"indoor": ["British Museum", "Tower of London", "Borough Market"],
               "outdoor": ["Westminster & Big Ben", "London Eye", "Hyde Park"]},
}


def get_attractions(destination, kind="all"):
    city = SIGHTS.get(destination.strip().lower())
    if not city:
        return "No curated list for this city. Use well-known attractions from your own knowledge."
    kinds = ("indoor", "outdoor") if kind == "all" else (kind,)
    return "\n".join(f"- {name} ({k})" for k in kinds for name in city.get(k, []))


def _spec(name, description, props, required):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": props, "required": required}}}


TOOLS = {
    "get_weather": (get_weather, _spec(
        "get_weather", "Real daily weather forecast for a city.",
        {"city": {"type": "string"}, "days": {"type": "integer"}}, ["city"])),
    "convert_currency": (convert_currency, _spec(
        "convert_currency", "Convert an amount between currencies (e.g. USD to PKR).",
        {"amount": {"type": "number"}, "from_cur": {"type": "string"}, "to_cur": {"type": "string"}},
        ["amount", "from_cur", "to_cur"])),
    "estimate_trip_costs": (estimate_trip_costs, _spec(
        "estimate_trip_costs", "Trip cost split in PKR plus whether it fits the budget.",
        {"destination": {"type": "string"}, "days": {"type": "integer"}, "people": {"type": "integer"},
         "budget_pkr": {"type": "number"}, "style": {"type": "string", "enum": list(STYLES)}},
        ["destination", "days", "people", "budget_pkr"])),
    "get_attractions": (get_attractions, _spec(
        "get_attractions", "Attractions for a destination tagged indoor/outdoor.",
        {"destination": {"type": "string"}, "kind": {"type": "string", "enum": ["all", "indoor", "outdoor"]}},
        ["destination"])),
}


def run_tool(name, args):
    """Run a tool; errors come back as text so the model can react."""
    if name not in TOOLS:
        return f"ERROR: unknown tool '{name}'"
    try:
        return str(TOOLS[name][0](**args))
    except Exception as exc:
        return f"ERROR: {exc}"


def assistant_turn(message):
    """Turn an SDK message that has tool calls into a plain history entry."""
    return {"role": "assistant", "content": message.content or "", "tool_calls": [
        {"id": c.id, "type": "function",
         "function": {"name": c.function.name, "arguments": c.function.arguments}}
        for c in message.tool_calls]}


def parse_args(raw):
    try:
        return json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}


# --------------------------------------------------------------------- agents
class Worker:
    def __init__(self, title, job, tools=(), json_only=False):
        self.title, self.tools, self.json_only = title, tuple(tools), json_only
        self.specs = [TOOLS[t][1] for t in self.tools]
        self.system = f"You are the {title}. {job}"
        if self.tools:
            self.system += "\nNever guess weather, prices or currency values - always use your tools."

    def run(self, task, context="", notify=print):
        history = [{"role": "system", "content": self.system},
                   {"role": "user", "content": f"Context:\n{context}\n\nTask: {task}"}]
        if not self.tools:
            extra = {"response_format": {"type": "json_object"}} if self.json_only else {}
            return (chat(history, **extra).content or "").strip()

        called = False
        for _ in range(8):
            msg = chat(history, tools=self.specs, tool_choice="auto" if called else "required")
            if not msg.tool_calls:
                return (msg.content or "").strip()
            history.append(assistant_turn(msg))
            for call in msg.tool_calls:
                out = run_tool(call.function.name, parse_args(call.function.arguments))
                called = True
                notify(f"🔧 {self.title} used `{call.function.name}` -> {out[:100]}")
                history.append({"role": "tool", "tool_call_id": call.id, "content": out})
        return "Stopped: max tool steps reached"


BUDGET = Worker(
    "Budget Agent",
    "Produce a cost split in PKR (flights, hotel, food, transport, activities, total, remaining). "
    "Call estimate_trip_costs with the exact trip facts. If over budget, retry with style 'budget' "
    "and suggest savings. Use a short markdown table. Keep it under 200 words.",
    tools=("estimate_trip_costs", "convert_currency"))
WRITER = Worker(
    "Writer",
    "Produce a clear day-by-day trip plan (Day 1, Day 2, ...) with morning/afternoon/evening. "
    "Check the weather with the tool, then use get_attractions: indoor places for hot or rainy days, "
    "outdoor for pleasant ones. Respect the budget in the context. Keep it under 200 words.",
    tools=("get_weather", "get_attractions"))
REVIEWER = Worker(
    "Reviewer",
    "Check that (1) the budget is within the trip budget, in PKR, and adds up, and (2) the plan covers "
    "every day, matches the weather and fits the budget. "
    'Reply ONLY with JSON: {"approved": true or false, "budget_issues": "...", "plan_issues": "..."}. '
    "Leave an issues string empty when that part is fine.",
    json_only=True)
CREW = {"budget": BUDGET, "writer": WRITER}  # run in this order

SPLITTER_PROMPT = """You are the orchestrator. Split the goal into steps for these workers: budget, writer.
The budget step must come first, then the writer step.
Reply ONLY with JSON:
{"steps": [{"worker": "budget", "task": "..."}, {"worker": "writer", "task": "..."}]}"""


def split_goal(goal):
    default = [{"worker": "budget", "task": f"Create the PKR cost split for: {goal}"},
               {"worker": "writer", "task": f"Create the day-by-day plan for: {goal}"}]
    try:
        reply = chat([{"role": "system", "content": SPLITTER_PROMPT}, {"role": "user", "content": goal}],
                     response_format={"type": "json_object"}).content
        steps = [s for s in extract_json(reply)["steps"] if s.get("worker") in CREW and s.get("task")]
        if {s["worker"] for s in steps} != set(CREW):
            return default
        return sorted(steps, key=lambda s: list(CREW).index(s["worker"]))
    except Exception:
        return default


def read_verdict(text):
    """-> (approved, budget_issues, plan_issues); unreadable output counts as approved."""
    try:
        d = extract_json(text)
        return bool(d.get("approved")), str(d.get("budget_issues", "")).strip(), str(d.get("plan_issues", "")).strip()
    except Exception:
        return True, "", ""


@dataclass
class TripResult:
    budget: str
    itinerary: str
    status: str


def run_trip(origin, destination, days, people, budget_pkr, review_rounds=2, on_event=None):
    """Full pipeline: split goal -> Budget -> Writer -> Reviewer loop."""
    emit = on_event or (lambda _m: None)
    goal = (f"Plan a {days}-day trip to {destination} for {people} people from {origin}. "
            f"Budget is {budget_pkr} PKR.")
    facts = (f"TRIP FACTS: origin={origin}, destination={destination}, days={days}, "
             f"people={people}, budget_pkr={budget_pkr}")

    context, out = facts, {}
    for step in split_goal(goal):
        worker = CREW[step["worker"]]
        emit(f"➡️ Hand-off to **{worker.title}**: {step['task']}")
        out[step["worker"]] = worker.run(step["task"], context, emit)
        context += f"\n\n[{worker.title}]\n{out[step['worker']]}"

    status = "Not reviewed"
    for n in range(1, review_rounds + 1):
        bundle = f"{facts}\n\n[BUDGET]\n{out['budget']}\n\n[PLAN]\n{out['writer']}"
        ok, budget_issues, plan_issues = read_verdict(REVIEWER.run("Review the budget and the plan.", bundle))
        emit(f"🔍 Reviewer round {n}: {'approved ✅' if ok else 'changes needed'}")
        if ok or not (budget_issues or plan_issues):
            status = f"Approved after {n - 1} revision(s)"
            break
        if budget_issues:
            out["budget"] = BUDGET.run(f"Fix these issues and return the FULL budget in PKR:\n{budget_issues}",
                                       f"{facts}\n\n[BUDGET]\n{out['budget']}", emit)
        if plan_issues:
            out["writer"] = WRITER.run(
                f"Fix these issues and return the FULL day-by-day plan (not the budget):\n{plan_issues}",
                f"{facts}\n\n[BUDGET]\n{out['budget']}\n\n[PLAN]\n{out['writer']}", emit)
        status = f"Revised {n}x"
    return TripResult(out["budget"], out["writer"], status)

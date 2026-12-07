"""
Trip Compass frontend (Streamlit).  Run:  streamlit run frontend.py
Needs backend.py next to it and GROQ_API_KEY in .env, Streamlit secrets, or the sidebar.
"""
import json
import os

import streamlit as st

st.set_page_config(page_title="Trip Compass", page_icon="🧭", layout="centered")

if not os.getenv("GROQ_API_KEY"):
    try:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
    except Exception:
        pass

from backend import HOME_CITY, TOOLS, assistant_turn, chat, parse_args, run_tool, run_trip  # noqa: E402

HISTORY_WINDOW = 20
MAX_STEPS = 6

GREETING = (
    "Hi! I'm your travel planning assistant ✈️\n\n"
    "Tell me where you want to go and I'll build a **budget** and a **day-by-day plan**. "
    "I can also check the weather, suggest attractions and convert currencies.\n\n"
    "Try: *\"Plan a 3-day trip to Dubai for 2 people, budget 400000 PKR\"*"
)
QUICK_STARTS = [
    "Plan a 3-day trip to Dubai for 2 people, budget 400000 PKR",
    "What's the weather like in Istanbul this week?",
    "I want to go to Bangkok",
]

# ------------------------------------------------------------- session memory
ss = st.session_state
ss.setdefault("messages", [{"role": "assistant", "content": GREETING}])  # shown on screen
ss.setdefault("history", [])      # text turns sent to the model
ss.setdefault("trip", None)       # last planned trip
ss.setdefault("last_plan", None)  # last budget + itinerary markdown


def new_chat():
    ss.messages = [{"role": "assistant", "content": GREETING}]
    ss.history, ss.trip, ss.last_plan = [], None, None


def queue(text):
    ss.pending_prompt = text


# -------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    if not os.getenv("GROQ_API_KEY"):
        typed = st.text_input("Groq API key", type="password")
        if typed:
            os.environ["GROQ_API_KEY"] = typed
    st.slider("Reviewer rounds", 0, 3, 2, key="revisions",
              help="How many times the Reviewer may send the plan back for fixes (0 = skip review).")
    st.toggle("Show agent activity", value=True, key="show_logs")
    st.button("🗑️ New chat", on_click=new_chat, use_container_width=True)

    st.divider()
    st.subheader("🧠 Trip memory")
    if ss.trip:
        t = ss.trip
        st.markdown(f"**From:** {t['origin']}  \n**To:** {t['destination']}  \n"
                    f"**Days:** {t['days']}  \n**People:** {t['people']}  \n"
                    f"**Budget:** {t['budget_pkr']:,} PKR")
    else:
        st.caption("No trip planned yet.")
    if ss.last_plan:
        st.download_button("⬇️ Download plan", ss.last_plan, file_name="trip_plan.md",
                           mime="text/markdown", use_container_width=True)

st.title("🧭 Trip Compass")
st.caption("Multi-agent trip planner with live weather & exchange rates")

if not os.getenv("GROQ_API_KEY"):
    st.info("Add your **GROQ_API_KEY** (in `.env` or the sidebar) to start chatting.")
    st.stop()

# ----------------------------------------------------------------- chat agent
PLAN_TRIP_TOOL = {"type": "function", "function": {
    "name": "plan_trip",
    "description": "Run the full multi-agent pipeline (budget + day-by-day plan + review). "
                   "Call ONLY when destination, days, people and budget are all known.",
    "parameters": {"type": "object", "properties": {
        "origin": {"type": "string", "description": f"Departure city, default {HOME_CITY}"},
        "destination": {"type": "string"},
        "days": {"type": "integer"},
        "people": {"type": "integer"},
        "budget_pkr": {"type": "number", "description": "Total trip budget in PKR"},
    }, "required": ["destination", "days", "people", "budget_pkr"]}}}
CHAT_TOOLS = [PLAN_TRIP_TOOL] + [spec for _, spec in TOOLS.values()]


def system_prompt():
    return f"""You are a friendly, concise travel-planning assistant. Users are usually travelling from Pakistan \
(default origin: Karachi, currency: PKR). Format answers in markdown.

RULES
- To plan a trip you need: destination, number of days, number of people, total budget. \
If any is missing, ask for ALL missing ones in one short message. Never invent them. Origin defaults to Karachi.
- If the budget is given in another currency, convert it to PKR with convert_currency first.
- When you have everything, call plan_trip. It shows the full budget and itinerary to the user itself, \
so afterwards just write a short summary (2-3 sentences: total vs budget) and offer tweaks. Do NOT repeat the plan.
- For changes ("make it 5 days", "cheaper", "add one more person") call plan_trip again with the \
remembered trip details plus the change.
- For quick questions use get_weather, get_attractions, convert_currency or estimate_trip_costs. \
Never guess weather, prices or exchange rates - use the tools.
- For other travel questions (tips, food, transport) answer from general knowledge. For visas and entry \
rules say they should verify on the official embassy/immigration website.
- Questions about the previously generated plan: answer from LAST PLAN below.
- Politely steer off-topic questions back to travel.

REMEMBERED TRIP: {json.dumps(ss.trip) if ss.trip else "none yet"}

LAST PLAN:
{ss.last_plan or "none yet"}"""


def handle_plan_trip(args, status, cards):
    try:
        trip = {
            "origin": str(args.get("origin") or HOME_CITY).strip(),
            "destination": str(args["destination"]).strip(),
            "days": min(max(int(args["days"]), 1), 14),
            "people": min(max(int(args["people"]), 1), 20),
            "budget_pkr": int(float(args["budget_pkr"])),
        }
        if trip["budget_pkr"] <= 0:
            raise ValueError("budget must be positive")
    except Exception as exc:
        return f"ERROR: invalid or missing details ({exc}). Ask the user for them."

    status.update(label=f"Planning {trip['days']}-day trip to {trip['destination']}...", state="running")
    try:
        result = run_trip(**trip, review_rounds=ss.revisions, on_event=status.write)
    except Exception as exc:
        return f"ERROR: planning failed ({exc}). Apologise and suggest trying again."

    ss.trip = trip
    card = (f"### 💰 Budget (PKR)\n{result.budget}\n\n"
            f"### 🗓️ Day-by-day plan: {trip['destination']}\n{result.itinerary}\n\n"
            f"*Review status: {result.status}*")
    ss.last_plan = card
    cards.append(card)
    return ("The full budget and itinerary were already shown to the user. Do not repeat them. "
            f"Budget summary for your reply:\n{result.budget}")


def answer(user_text, status):
    convo = ([{"role": "system", "content": system_prompt()}]
             + ss.history[-HISTORY_WINDOW:] + [{"role": "user", "content": user_text}])
    cards, reply = [], None

    for _ in range(MAX_STEPS):
        msg = chat(convo, tools=CHAT_TOOLS, tool_choice="auto")
        if not msg.tool_calls:
            reply = (msg.content or "").strip()
            break
        convo.append(assistant_turn(msg))
        for call in msg.tool_calls:
            name, args = call.function.name, parse_args(call.function.arguments)
            if name == "plan_trip":
                out = handle_plan_trip(args, status, cards)
            else:
                out = run_tool(name, args)
                status.write(f"🔧 `{name}` {args} -> {out[:120]}")
            convo.append({"role": "tool", "tool_call_id": call.id, "content": out})

    if reply is None:
        reply = "Sorry, I got stuck on that one. Could you rephrase or give me a bit more detail?"
    elif not reply and cards:
        reply = "Let me know if you'd like any changes: more days, a lower budget, different activities. 😊"

    ss.history += [{"role": "user", "content": user_text}, {"role": "assistant", "content": reply}]
    return "\n\n".join(cards + ([reply] if reply else []))


# -------------------------------------------------------------------- chat UI
for m in ss.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if len(ss.messages) == 1 and "pending_prompt" not in ss:
    st.caption("Quick start:")
    for example in QUICK_STARTS:
        st.button(example, on_click=queue, args=(example,))

user_input = st.chat_input("Plan a trip, check weather, convert currency...") or ss.pop("pending_prompt", None)

if user_input:
    ss.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)
    with st.chat_message("assistant"):
        status = st.status("Thinking...", expanded=ss.show_logs)
        try:
            reply = answer(user_input, status)
            status.update(label="Done", state="complete", expanded=False)
        except Exception as exc:
            reply = f"⚠️ Something went wrong: {exc}\n\nPlease try again."
            status.update(label="Error", state="error")
        st.markdown(reply)
    ss.messages.append({"role": "assistant", "content": reply})
    st.rerun()

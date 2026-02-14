"""
🌍 AI Travel Companion — Streamlit + Groq + DuckDuckGo
A fully-functional AI Travel Planner Agent.
"""

import streamlit as st
from groq import Groq
from duckduckgo_search import DDGS
from datetime import date, timedelta
from urllib.parse import quote_plus

# ──────────────────────────────────────────────
# Page Configuration
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="AI Travel Companion",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────
st.markdown("""
<style>
/* ---------- Global ---------- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="st-"] {
    font-family: 'Inter', sans-serif;
}

/* ---------- Hero header ---------- */
.hero {
    background: linear-gradient(135deg, #0f2027 0%, #203a43 40%, #2c5364 100%);
    padding: 2.5rem 2rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    text-align: center;
    box-shadow: 0 8px 32px rgba(0, 0, 0, .35);
}
.hero h1 {
    color: #ffffff;
    font-size: 2.6rem;
    font-weight: 800;
    margin: 0;
    letter-spacing: -0.5px;
}
.hero p {
    color: #a8d8ea;
    font-size: 1.1rem;
    margin-top: .5rem;
}

/* ---------- Metric cards ---------- */
.metric-card {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    border: 1px solid rgba(255, 255, 255, .08);
    border-radius: 14px;
    padding: 1.4rem 1.2rem;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0, 0, 0, .25);
    transition: transform .2s ease, box-shadow .2s ease;
}
.metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 30px rgba(0, 0, 0, .4);
}
.metric-card .icon { font-size: 2rem; }
.metric-card .label {
    color: #8892b0;
    font-size: .78rem;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: .4rem;
}
.metric-card .value {
    color: #e6f1ff;
    font-size: 1.15rem;
    font-weight: 600;
    margin-top: .25rem;
}

/* ---------- Section headers ---------- */
.section-header {
    font-size: 1.35rem;
    font-weight: 700;
    color: #e6f1ff;
    margin: 1.4rem 0 .8rem;
    padding-bottom: .4rem;
    border-bottom: 2px solid rgba(100, 255, 218, .3);
}

/* ---------- Link button ---------- */
.link-btn {
    display: inline-block;
    background: linear-gradient(135deg, #0ea5e9 0%, #6366f1 100%);
    color: #ffffff !important;
    padding: .75rem 1.8rem;
    border-radius: 10px;
    text-decoration: none;
    font-weight: 600;
    font-size: .95rem;
    transition: transform .15s ease, box-shadow .15s ease;
    margin: .4rem .5rem .4rem 0;
    box-shadow: 0 4px 14px rgba(99, 102, 241, .35);
}
.link-btn:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(99, 102, 241, .5);
}

/* ---------- Tab styling ---------- */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px 8px 0 0;
    padding: 10px 24px;
    font-weight: 600;
}

/* ---------- Sidebar polish ---------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
}
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    color: #e2e8f0;
}
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# TravelAgent Class
# ──────────────────────────────────────────────
class TravelAgent:
    """Core agent wrapping Groq + DuckDuckGo for travel planning."""

    MODEL = "openai/gpt-oss-120b"

    def __init__(self, api_key: str):
        self.client = Groq(api_key=api_key)

    # ---------- LLM helper ----------
    def _chat(self, prompt: str) -> str:
        """Send a prompt to Groq and return the full response text."""
        completion = self.client.chat.completions.create(
            model=self.MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=1,
            max_completion_tokens=8192,
            top_p=1,
            stream=False,
        )
        return completion.choices[0].message.content

    # ---------- Web Search ----------
    def search_web(self, query: str, max_results: int = 5) -> list[dict]:
        """Search DuckDuckGo for real-time info (weather, events, news)."""
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=max_results))
            return results
        except Exception as e:
            st.warning(f"⚠️ Web search encountered an issue: {e}")
            return []

    # ---------- Itinerary Generation ----------
    def generate_itinerary(
        self,
        destination: str,
        start_date: date,
        end_date: date,
        budget: int,
        interests: list[str],
        travel_style: str,
    ) -> str:
        num_days = (end_date - start_date).days + 1

        # Gather live context
        weather_results = self.search_web(
            f"weather forecast {destination} {start_date.strftime('%B %Y')}"
        )
        events_results = self.search_web(
            f"events festivals {destination} {start_date.strftime('%B %Y')}"
        )

        weather_context = "\n".join(
            [f"- {r.get('title', '')}: {r.get('body', '')}" for r in weather_results[:3]]
        ) or "No live weather data available."

        events_context = "\n".join(
            [f"- {r.get('title', '')}: {r.get('body', '')}" for r in events_results[:3]]
        ) or "No live event data available."

        prompt = f"""You are a world-class travel planner. Create a detailed, exciting, and practical
day-by-day travel itinerary using the details below.

**Destination:** {destination}
**Dates:** {start_date.strftime('%b %d, %Y')} → {end_date.strftime('%b %d, %Y')} ({num_days} days)
**Budget Level:** ${budget:,} total
**Interests:** {', '.join(interests) if interests else 'General sightseeing'}
**Travel Style:** {travel_style}

**Live Weather Context:**
{weather_context}

**Upcoming Events / Festivals:**
{events_context}

---

**Instructions — follow these strictly:**
1. Think step-by-step. First consider the best neighbourhoods to stay in, then plan logistics, then fill each day.
2. For EACH day, provide:
   - **Morning / Afternoon / Evening** blocks with specific activities, places, and rough timings.
   - At least one local food recommendation per day (restaurant name or dish).
   - Estimated cost breakdowns where possible.
3. Add a short "Pro Tip 💡" at the end of each day.
4. Make the tone enthusiastic and inspiring — like a knowledgeable friend sharing insider secrets.
5. Format the output in clean **Markdown** with headers for each day.
"""
        return self._chat(prompt)

    # ---------- Travel Tips ----------
    def get_travel_tips(
        self,
        destination: str,
        start_date: date,
        end_date: date,
        budget: int,
        travel_style: str,
    ) -> str:
        prompt = f"""You are a seasoned travel advisor. Provide comprehensive travel tips and logistics
for a trip to **{destination}** from {start_date.strftime('%b %d, %Y')} to {end_date.strftime('%b %d, %Y')}.

Budget: ${budget:,} | Travel Style: {travel_style}

Cover these sections in clean Markdown:

## 💰 Estimated Cost Breakdown
- Flights (economy estimate)
- Accommodation per night (budget / mid-range / luxury)
- Daily food & drink
- Local transportation
- Activities & entrance fees
- Miscellaneous / shopping

## 🧳 Packing List
- Weather-appropriate clothing
- Essential gadgets & accessories
- Documents & travel essentials
- Health & safety items

## 🛡️ Safety Tips
- Common scams to avoid
- Areas to be cautious in
- Emergency numbers & embassy info
- Health precautions (vaccinations, water safety, etc.)

## 🗣️ Useful Local Phrases
- Greetings, thank you, please, excuse me, help
- How to ask for directions, order food, and bargain

## 📱 Must-Have Apps
- Navigation, translation, local transit, food delivery, ride-hailing

Be specific to {destination}. Keep the tone friendly and practical.
"""
        return self._chat(prompt)

    # ---------- Deep-link Generation ----------
    @staticmethod
    def find_flights_hotels(
        destination: str, start_date: date, end_date: date
    ) -> dict:
        dest_encoded = quote_plus(destination)
        sd = start_date.strftime("%Y-%m-%d")
        ed = end_date.strftime("%Y-%m-%d")

        return {
            "google_flights": (
                f"https://www.google.com/travel/flights?q=Flights+to"
                f"+{dest_encoded}&d={sd}&r={ed}"
            ),
            "booking_com": (
                f"https://www.booking.com/searchresults.html"
                f"?ss={dest_encoded}&checkin={sd}&checkout={ed}"
            ),
            "hostelworld": (
                f"https://www.hostelworld.com/find/s"
                f"?q={dest_encoded}&dateFrom={sd}&dateTo={ed}"
            ),
            "tripadvisor": (
                f"https://www.tripadvisor.com/Search?q={dest_encoded}"
            ),
            "google_maps": (
                f"https://www.google.com/maps/search/{dest_encoded}"
            ),
        }


# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ✈️ Trip Configuration")
    st.markdown("---")

    api_key = st.text_input(
        "🔑 Groq API Key",
        type="password",
        placeholder="Paste your Groq API key here…",
        help="Get a free key at https://console.groq.com/keys",
    )

    st.markdown("### 📍 Destination")
    destination = st.text_input(
        "Where to?",
        placeholder="e.g. Tokyo, Japan",
        label_visibility="collapsed",
    )

    st.markdown("### 📅 Travel Dates")
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start", value=date.today() + timedelta(days=30))
    with col2:
        end_date = st.date_input("End", value=date.today() + timedelta(days=37))

    st.markdown("### 💵 Budget")
    budget = st.slider(
        "Total budget ($)",
        min_value=200,
        max_value=20000,
        value=3000,
        step=100,
        format="$%d",
        label_visibility="collapsed",
    )

    st.markdown("### 🎯 Interests")
    interests = st.multiselect(
        "Pick your interests",
        options=[
            "🍜 Food & Cuisine",
            "🏛️ History & Culture",
            "🌿 Nature & Outdoors",
            "🧗 Adventure & Sports",
            "🧘 Relaxation & Wellness",
            "🛍️ Shopping",
            "🎭 Arts & Entertainment",
            "📸 Photography",
            "🌙 Nightlife",
        ],
        default=["🍜 Food & Cuisine", "🏛️ History & Culture"],
        label_visibility="collapsed",
    )

    st.markdown("### 👥 Travel Style")
    travel_style = st.radio(
        "Who's going?",
        options=["🧑 Solo", "💑 Couple", "👨‍👩‍👧‍👦 Family", "👯 Friends"],
        horizontal=True,
        label_visibility="collapsed",
    )

    st.markdown("---")
    generate_btn = st.button("🚀 Generate My Travel Plan", use_container_width=True, type="primary")


# ──────────────────────────────────────────────
# Hero Header
# ──────────────────────────────────────────────
st.markdown(
    """
    <div class="hero">
        <h1>🌍 AI Travel Companion</h1>
        <p>Smart itineraries powered by AI — your personal travel planner in seconds.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ──────────────────────────────────────────────
# Validation & Generation
# ──────────────────────────────────────────────
if generate_btn:
    if not api_key:
        st.error("🔒 **Please enter your Groq API Key** in the sidebar to unlock the planner.")
        st.stop()
    if not destination:
        st.warning("📍 **Please enter a destination** in the sidebar.")
        st.stop()
    if end_date <= start_date:
        st.warning("📅 **End date must be after the start date.**")
        st.stop()

    try:
        agent = TravelAgent(api_key)
    except Exception as e:
        st.error(f"❌ Failed to initialise Groq: {e}")
        st.stop()

    num_days = (end_date - start_date).days + 1

    # Summary cards
    cols = st.columns(4)
    cards = [
        ("📍", "Destination", destination),
        ("📅", "Duration", f"{num_days} day{'s' if num_days > 1 else ''}"),
        ("💵", "Budget", f"${budget:,}"),
        ("👥", "Style", travel_style),
    ]
    for col, (icon, label, value) in zip(cols, cards):
        col.markdown(
            f"""<div class="metric-card">
                <div class="icon">{icon}</div>
                <div class="label">{label}</div>
                <div class="value">{value}</div>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # --- Generate itinerary ---
    with st.spinner("🔍 Researching destination & crafting your perfect itinerary…"):
        itinerary = agent.generate_itinerary(
            destination, start_date, end_date, budget, interests, travel_style
        )
        st.session_state["itinerary"] = itinerary

    # --- Generate tips ---
    with st.spinner("💡 Compiling travel tips & logistics…"):
        tips = agent.get_travel_tips(destination, start_date, end_date, budget, travel_style)
        st.session_state["tips"] = tips

    # --- Generate links ---
    links = TravelAgent.find_flights_hotels(destination, start_date, end_date)
    st.session_state["links"] = links
    st.session_state["destination"] = destination

    st.success("✅ Your travel plan is ready! Explore the tabs below. 🎉")


# ──────────────────────────────────────────────
# Display Tabs (from session_state)
# ──────────────────────────────────────────────
if "itinerary" in st.session_state:
    tab1, tab2, tab3 = st.tabs([
        "📋 The Plan",
        "💡 Tips & Logistics",
        "🔗 Map & Links",
    ])

    with tab1:
        st.markdown('<div class="section-header">📋 Your Day-by-Day Itinerary</div>', unsafe_allow_html=True)
        st.markdown(st.session_state["itinerary"])

    with tab2:
        st.markdown('<div class="section-header">💡 Travel Tips & Logistics</div>', unsafe_allow_html=True)
        st.markdown(st.session_state["tips"])

    with tab3:
        st.markdown('<div class="section-header">🔗 Flights, Hotels & Maps</div>', unsafe_allow_html=True)

        links = st.session_state.get("links", {})
        dest = st.session_state.get("destination", "")

        st.markdown("#### ✈️ Book Flights")
        st.markdown(
            f'<a class="link-btn" href="{links.get("google_flights", "#")}" target="_blank">'
            f"🛫 Search Google Flights</a>",
            unsafe_allow_html=True,
        )

        st.markdown("#### 🏨 Find Accommodation")
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(
                f'<a class="link-btn" href="{links.get("booking_com", "#")}" target="_blank">'
                f"🏨 Booking.com</a>",
                unsafe_allow_html=True,
            )
        with col_b:
            st.markdown(
                f'<a class="link-btn" href="{links.get("hostelworld", "#")}" target="_blank">'
                f"🛏️ Hostelworld</a>",
                unsafe_allow_html=True,
            )

        st.markdown("#### 🗺️ Explore")
        col_c, col_d = st.columns(2)
        with col_c:
            st.markdown(
                f'<a class="link-btn" href="{links.get("tripadvisor", "#")}" target="_blank">'
                f"⭐ TripAdvisor</a>",
                unsafe_allow_html=True,
            )
        with col_d:
            st.markdown(
                f'<a class="link-btn" href="{links.get("google_maps", "#")}" target="_blank">'
                f"📍 Google Maps</a>",
                unsafe_allow_html=True,
            )

        # Embedded map
        st.markdown("#### 🗺️ Destination Map")
        if dest:
            map_query = quote_plus(dest)
            st.markdown(
                f'<iframe width="100%" height="450" style="border:0; border-radius:12px;" '
                f'loading="lazy" allowfullscreen referrerpolicy="no-referrer-when-downgrade" '
                f'src="https://www.google.com/maps/embed/v1/place?key=AIzaSyBFw0Qbyq9zTFTd-tUY6dZWTgaQzuU17R8'
                f'&q={map_query}"></iframe>',
                unsafe_allow_html=True,
            )
        else:
            st.info("Enter a destination to see the map.")

else:
    # Landing state — no plan generated yet
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align:center; padding: 3rem 1rem;">
            <p style="font-size:4rem; margin-bottom:.5rem;">🗺️</p>
            <h3 style="color:#94a3b8;">Configure your dream trip in the sidebar</h3>
            <p style="color:#64748b;">
                Set your destination, dates, budget & interests — then hit
                <strong>Generate My Travel Plan</strong> to get a personalised AI itinerary.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ──────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#64748b; font-size:.8rem;'>"
    "Built with ❤️ using Streamlit & Groq — your AI-powered travel companion."
    "</p>",
    unsafe_allow_html=True,
)

import streamlit as st
from trip_agents import TripTasks, TripAgents
from crewai import Crew
from dotenv import load_dotenv
import os
import re

# Load API key
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

st.set_page_config(page_title="AI Travel Planner", page_icon="🌍", layout="wide")
st.title("🌍 AI Travel Planner with CrewAI + Gemini")
st.write("Plan your next trip with multiple AI travel experts working together!")

# --- User Inputs ---
with st.form("trip_form"):
    travel_type = st.selectbox("Travel Type", ["Solo", "Family", "Couple", "Friends"])
    interests = st.multiselect("Interests", ["Culture", "Food", "History", "Adventure", "Shopping", "Nature"])
    season = st.selectbox("Season", ["Spring", "Summer", "Autumn", "Winter"])
    min_budget = st.number_input("Minimum Budget (₹)", min_value=1000, value=5000, step=500)
    max_budget = st.number_input("Maximum Budget (₹)", min_value=1000, value=20000, step=500)
    submitted = st.form_submit_button("Plan My Trip ✈️")

if submitted:
    if min_budget > max_budget:
        st.error("⚠️ Minimum budget cannot exceed maximum budget.")
    else:
        st.info("⏳ Running the AI travel crew... this may take a moment.")

        input_data = {
            "travel_type": travel_type,
            "interests": interests,
            "season": season,
            "min_budget": min_budget,
            "max_budget": max_budget
        }

        # --- Setup Agents and Tasks ---
        trip_agents = TripAgents(api_key=GEMINI_API_KEY)
        trip_tasks = TripTasks()

        city_agent = trip_agents.city_selector_agent()
        local_agent = trip_agents.local_expert_agent()
        planner_agent = trip_agents.travel_planner_agent()
        budget_agent = trip_agents.budget_manager_agent()

        # --- City selection task including budget constraints ---
        city_task = trip_tasks.city_selection_task(city_agent, input_data)
        crew = Crew(agents=[city_agent], tasks=[city_task], verbose=True)

        try:
            result = crew.kickoff()
            raw_text = result.tasks_output[0].raw

            # --- Parse AI city output ---
            pattern = r"\*\s+\*\*(.*?)\*\*:\s+(.*?)(?=\n\*|$)"
            matches = re.findall(pattern, raw_text, re.DOTALL)
            if not matches:
                st.error("⚠️ No cities were suggested by AI.")
            else:
                cities = [{"name": m[0].strip(), "description": m[1].strip()} for m in matches]

                # --- Filter cities based on budget in the description if AI returns price estimates ---
                filtered_cities = []
                for city in cities:
                    # Extract estimated cost from text (if AI provides $ or ₹ amounts)
                    budget_matches = re.findall(r'₹\s*([\d,]+)', city["description"])
                    if budget_matches:
                        estimated = int(budget_matches[0].replace(',', ''))
                        if min_budget <= estimated <= max_budget:
                            filtered_cities.append(city)
                    else:
                        # If no budget mentioned, include city by default
                        filtered_cities.append(city)

                if not filtered_cities:
                    st.warning("⚠️ No cities match your budget range. Showing all suggestions instead.")
                    filtered_cities = cities

                # --- Display filtered cities with itinerary and budget ---
                for city in filtered_cities:
                    st.subheader(city["name"])
                    st.write(city["description"])

                    # Local insights
                    local_task = trip_tasks.city_search_task(local_agent, city["name"])
                    crew = Crew(agents=[local_agent], tasks=[local_task], verbose=True)
                    local_result = crew.kickoff()
                    st.write("**Local Insights:**")
                    st.write(local_result.tasks_output[0].raw)

                    # Itinerary
                    itinerary_task = trip_tasks.itinerary_creation_task(planner_agent, input_data, city["name"])
                    crew = Crew(agents=[planner_agent], tasks=[itinerary_task], verbose=True)
                    itinerary_result = crew.kickoff()
                    itinerary_text = itinerary_result.tasks_output[0].raw
                    st.write("**5-Day Itinerary:**")
                    st.write(itinerary_text)

                    # Budget
                    budget_task = trip_tasks.budget_planning_task(budget_agent, itinerary_text)
                    crew = Crew(agents=[budget_agent], tasks=[budget_task], verbose=True)
                    budget_result = crew.kickoff()
                    budget_text = budget_result.tasks_output[0].raw

                    # Convert to INR if needed (assumes AI returns $)
                    budget_text_inr = re.sub(r'\$\s*([\d,]+)', lambda m: f"₹{int(m.group(1).replace(',',''))*82:,}", budget_text)
                    st.write("**Estimated Budget:**")
                    st.write(budget_text_inr)
                    st.markdown("---")

        except Exception as e:
            st.error(f"Error running trip crew: {e}")

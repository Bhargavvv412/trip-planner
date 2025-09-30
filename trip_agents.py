from crewai import Agent, Task, LLM

# -----------------------------
# Agents
# -----------------------------
class TripAgents:
    def __init__(self, api_key):
        self.llm = LLM(
            model="gemini/gemini-2.5-flash",  # provider + model
            api_key=api_key,
            temperature=0.5
        )

    def city_selector_agent(self):
        return Agent(
            role="City Selection Expert",
            goal="Identify the best cities to visit based on user preferences.",
            backstory="A world explorer with deep knowledge of cities, culture, and history.",
            llm=self.llm,
            verbose=True
        )

    def local_expert_agent(self):
        return Agent(
            role="Local Destination Expert",
            goal="Provide detailed insights about selected cities, including top attractions, local customs, and hidden gems.",
            backstory="A knowledgeable local guide with first-hand experience.",
            llm=self.llm,
            verbose=True
        )

    def travel_planner_agent(self):
        return Agent(
            role="Travel Planner",
            goal="Create detailed day-by-day itineraries with time allocations, transport options, and activity sequencing.",
            backstory="An experienced travel coordinator with excellent planning skills.",
            llm=self.llm,
            verbose=True
        )

    def budget_manager_agent(self):
        return Agent(
            role="Budget Optimization Expert",
            goal="Optimize the travel plan to minimize costs while maximizing experiences.",
            backstory="A financial planner specializing in travel budgeting and cost optimization.",
            llm=self.llm,
            verbose=True
        )


# -----------------------------
# Tasks
# -----------------------------
class TripTasks:
    def city_selection_task(self, agent, input_data):
        return Task(
            name="city_selection",
            description=(
                f"Analyze user preferences and select the best destinations:\n"
                f"- Travel Type: {input_data['travel_type']}\n"
                f"- Interests: {input_data['interests']}\n"
                f"- Season: {input_data['season']}\n"
                "Output: Provide 3 city options with a brief rationale for each."
            ),
            agent=agent,
            expected_output="A bullet-point list of 3 cities with 2-sentence explanations each."
        )

    def city_search_task(self, agent, city):
        return Task(
            name="city_research",
            description=f"Research and summarize travel information for {city}, including top attractions, customs, and hidden gems.",
            agent=agent,
            expected_output="A summary with attractions, local customs, and hidden gems for the city."
        )

    def itinerary_creation_task(self, agent, input_data, city):
        return Task(
            name="itinerary_creation",
            description=(
                f"Create a 5-day itinerary for {city} based on:\n"
                f"- Traveler Profile: {input_data['travel_type']}\n"
                f"- Interests: {input_data['interests']}\n"
                f"- Season: {input_data['season']}\n"
                "Include daily schedules, transport suggestions, and activities."
            ),
            agent=agent,
            expected_output="A detailed 5-day itinerary with daily schedules, transport, and activities."
        )

    def budget_planning_task(self, agent, itinerary):
        return Task(
            name="budget_planning",
            description=f"Optimize this itinerary for cost while keeping experiences high-quality:\n{itinerary}",
            agent=agent,
            expected_output="A cost-optimized version of the itinerary with estimated expenses."
        )

import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, LLM, Process
from crewai_tools import TavilySearchTool

# Load API keys from .env
load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("GROQ_API_KEY")

# 1. Initialize the LLM (Llama-3-70b via Groq for speed)
llm = LLM(
    model="openai/llama-3.3-70b-versatile",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.7
)

# 2. Initialize the Tavily Search Tool
# This tool is optimized to give the agent exactly what it needs
search_tool = TavilySearchTool()

# 3. Define the Researcher Agent
# Since you're interested in Competitive Pokemon, let's keep that theme!
researcher = Agent(
    role='Lead Meta Researcher',
    goal='Find current Gen 9 OU competitive Pokemon trends',
    backstory="""You are an expert analyst for Smogon and Pokemon Showdown. 
    You excel at finding the latest tournament results and meta shifts.""",
    tools=[search_tool],
    verbose=True, # This lets you see the "Agentic" thinking in the terminal
    llm=llm
)

# 4. Define the Task
research_task = Task(
    description="""The agent must monitor a live news feed for geopolitical events or natural disasters (using Tavily). 
    If a disruption is found, it must identify which "tier-1" suppliers are impacted, check their public inventory/shipping data
    , and propose 3 alternative logistics routes with cost-vs-speed trade-offs.""",
    expected_output="""A "Risk Mitigation Brief" featuring an impact map, a list of affected shipping ports, and a table comparing 3 rerouting options (e.g., Sea vs. Air vs. Land) with estimated delivery delays.""",
    agent=researcher
)

# 5. Assemble the Crew
crew = Crew(
    agents=[researcher],
    tasks=[research_task],
    process=Process.sequential
)

# 6. Kickoff the process
print("--- Starting Agentic Search ---")
result = crew.kickoff()

print("\n\n########################")
print("## FINAL META REPORT:")
print("########################\n")
print(result)

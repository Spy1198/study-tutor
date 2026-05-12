# Agentic RAG: Strategic Meta Analysis System
Built on **Garuda Linux**, this system utilizes multi-agent orchestration to perform real-time research and risk mitigation analysis.

## 🚀 Overview
An autonomous agent system designed to bridge the gap between real-time web data and strategic decision-making. The project demonstrates advanced **Agentic RAG** (Retrieval-Augmented Generation) patterns by coordinating specialized agents to solve complex, multi-step tasks.

## 🛠 Tech Stack
- **Orchestration:** [CrewAI](https://www.crewai.com/)
- **Inference:** [Groq](https://groq.com/) (Llama 3.3 70B)
- **Search Engine:** [Tavily AI](https://tavily.com/)
- **Environment:** Garuda Linux (Dragonized Edition)
- **Package Manager:** `uv`

## 📋 Features
- **Real-time Web Research:** Agents use Tavily to bypass LLM training cutoffs.
- **Agentic Reasoning:** Implements a "Thought-Action-Observation" loop for complex problem-solving.
- **Provider Routing:** Custom OpenAI-compatible routing to high-performance Groq inference.

## ⚙️ SSetup & Installation
1. **Clone the repo:**
   ```bash
   git clone [https://github.com/Spy1198/Agentic-RAG.git](https://github.com/Spy1198/Agentic-RAG.git)
   cd Agentic-RAG
2. Install dependencies using uv:
   uv sync
3. Configure Environment:
   Create a .env file in the root directory and add your API keys:

   GROQ_API_KEY=your_actual_key_here
   TAVILY_API_KEY=your_actual_key_here

"""04 · ModelRouterMiddleware: Jev picks the fast or powerful model per request.

Needs TYPESAFE_API_KEY and GROQ_API_KEY.
"""

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import ModelChoice, ModelRouterMiddleware
from langchain_typesafe import TypeSafeClassifier

load_dotenv()

# Local Jev on Ollama. Same class, same API.
classifier = TypeSafeClassifier(
    base_url="http://localhost:11434", model="tev1", api_key="ollama"
)

router = ModelRouterMiddleware(
    choices={
        "fast": ModelChoice(
            model="groq:openai/gpt-oss-20b",
            criteria="Direct lookups, short factual answers, and small localized edits.",
        ),
        "powerful": ModelChoice(
            model="groq:openai/gpt-oss-120b",
            criteria="Multi-step reasoning, architecture, and high-stakes decisions.",
        ),
    },
    instructions="Choose the least costly model that can complete the task well.",
    classifier=classifier,
)

# Placeholder model; the router picks the real one.
agent = create_agent("groq:openai/gpt-oss-20b", middleware=[router])


if __name__ == "__main__":
    for task in [
        "What is the capital of Australia? Answer in one word.",
        # "We're migrating a monolith with a 2TB Postgres database to microservices "
        # "with zero downtime. Propose a phased plan and call out the two riskiest steps.",

        "What is the capital of India? Answer in one word."
    ]:
        result = agent.invoke({"messages": [{"role": "user", "content": task}]})

        # The full ChoiceAnswer lives in state.
        route = result["model_route"]
        reply = result["messages"][-1]
        print(f"task:   {task!r}")
        print(f"jev:    {route.choice}  (confidence {route.confidence:.3f})")
        print(f"model:  {reply.response_metadata.get('model_name')}")
        print(f"answer: {reply.text[:160]!r}{'…' if len(reply.text) > 160 else ''}")
        print()
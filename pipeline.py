from agents import (
    build_reader_agent,
    build_search_agent,
    writer_chain,
    critic_chain,
)

from groq import RateLimitError


# ==========================================
# TEXT LIMITER
# ==========================================

def limit_text(text, max_chars=4000):

    if not isinstance(text, str):
        text = str(text)

    if len(text) > max_chars:
        return text[:max_chars] + "\n\n[Content truncated]"

    return text


# ==========================================
# AGENT RESPONSE EXTRACTOR
# ==========================================

def get_agent_response(response):

    messages = response.get("messages", [])

    if not messages:
        return "No response received from agent."

    return str(messages[-1].content)


# ==========================================
# RESEARCH PIPELINE
# ==========================================

def run_research_pipeline(topic: str) -> dict:

    if not topic or not topic.strip():
        return {
            "search_results": None,
            "scraped_content": None,
            "report": None,
            "feedback": None,
            "error": "Please enter a research topic.",
        }

    state = {
        "search_results": None,
        "scraped_content": None,
        "report": None,
        "feedback": None,
        "error": None,
    }

    try:

        # ==========================================
        # STEP 1 - SEARCH AGENT
        # ==========================================

        print("\n" + "=" * 50)
        print("STEP 1 - Search Agent is working...")
        print("=" * 50)

        search_agent = build_search_agent()

        search_result = search_agent.invoke({
            "messages": [
                (
                    "user",
                    f"Find recent, reliable information about: {topic}. "
                    "Return the 5 most relevant sources with URLs "
                    "and concise summaries."
                )
            ]
        })

        state["search_results"] = limit_text(
            get_agent_response(search_result),
            max_chars=3500,
        )

        if not state["search_results"]:
            raise RuntimeError("Search returned no results.")

        print("\nSearch completed.")

        # ==========================================
        # STEP 2 - READER AGENT
        # ==========================================

        print("\n" + "=" * 50)
        print("STEP 2 - Reader Agent is scraping resources...")
        print("=" * 50)

        reader_agent = build_reader_agent()

        reader_result = reader_agent.invoke({
            "messages": [
                (
                    "user",
                    f"Research topic: {topic}\n\n"
                    "Choose the most relevant URL from these search results. "
                    "Scrape it and return useful facts, statistics, "
                    "explanations and source URL. "
                    "Keep your response concise.\n\n"
                    f"Search Results:\n{state['search_results']}"
                )
            ]
        })

        state["scraped_content"] = limit_text(
            get_agent_response(reader_result),
            max_chars=4500,
        )

        print("\nReading completed.")

        # ==========================================
        # STEP 3 - WRITER CHAIN
        # ==========================================

        print("\n" + "=" * 50)
        print("STEP 3 - Writer is drafting the report...")
        print("=" * 50)

        research_combined = (
            f"SEARCH RESULTS:\n{state['search_results']}\n\n"
            f"SCRAPED CONTENT:\n{state['scraped_content']}"
        )

        research_combined = limit_text(
            research_combined,
            max_chars=7500,
        )

        state["report"] = writer_chain.invoke({
            "topic": topic,
            "research": research_combined,
        })

        print("\nFinal Report:\n")
        print(state["report"])

        # ==========================================
        # STEP 4 - CRITIC CHAIN
        # ==========================================

        print("\n" + "=" * 50)
        print("STEP 4 - Critic is reviewing the report...")
        print("=" * 50)

        critic_input = limit_text(
            state["report"],
            max_chars=6500,
        )

        state["feedback"] = critic_chain.invoke({
            "report": critic_input,
        })

        print("\nCritic Report:\n")
        print(state["feedback"])

        print("\nResearch pipeline completed successfully!")

        return state

    except RateLimitError:

        state["error"] = (
            "Groq API rate limit reached. "
            "Please wait for your quota to reset."
        )

        print(f"\nResearch failed: {state['error']}")

        return state

    except Exception as e:

        state["error"] = f"Research failed: {str(e)}"

        print(f"\n{state['error']}")

        return state


# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    topic = input("\nEnter a research topic: ").strip()

    result = run_research_pipeline(topic)

    if result["error"]:
        print(f"\nResearch failed: {result['error']}")

    else:
        print("\nResearch pipeline completed successfully!")


from agents import (
    build_reader_agent,
    build_search_agent,
    writer_chain,
    critic_chain
)


# Limit text to control token consumption
def limit_text(text, max_chars=4000):
    if not isinstance(text, str):
        text = str(text)

    if len(text) > max_chars:
        return text[:max_chars] + "\n\n[Content truncated]"

    return text


def run_research_pipeline(topic: str) -> dict:

    state = {}

    # STEP 1 - SEARCH AGENT
    print("\n" + "=" * 50)
    print("STEP 1 - Search Agent is working...")
    print("=" * 50)

    search_agent = build_search_agent()

    search_result = search_agent.invoke({
        "messages": [
            ("user",
             f"Find recent, reliable information about: {topic}. "
             "Return the 5 most relevant sources with URLs and concise summaries.")
        ]
    })

    state["search_results"] = limit_text(
        search_result["messages"][-1].content,
        max_chars=3500
    )

    print("\nSearch completed.")

    # STEP 2 - READER AGENT
    print("\n" + "=" * 50)
    print("STEP 2 - Reader Agent is scraping resources...")
    print("=" * 50)

    reader_agent = build_reader_agent()

    reader_result = reader_agent.invoke({
        "messages": [
            ("user",
             f"Research topic: {topic}\n\n"
             "Choose the most relevant URL from these search results. "
             "Scrape it and return only the most useful facts, "
             "statistics, explanations and source URL. "
             "Keep your response concise.\n\n"
             f"Search Results:\n{state['search_results']}")
        ]
    })

    state["scraped_content"] = limit_text(
        reader_result["messages"][-1].content,
        max_chars=4500
    )

    print("\nReading completed.")

    # STEP 3 - WRITER CHAIN
    print("\n" + "=" * 50)
    print("STEP 3 - Writer is drafting the report...")
    print("=" * 50)

    research_combined = (
        f"SEARCH RESULTS:\n{state['search_results']}\n\n"
        f"SCRAPED CONTENT:\n{state['scraped_content']}"
    )

    research_combined = limit_text(
        research_combined,
        max_chars=7500
    )

    state["report"] = writer_chain.invoke({
        "topic": topic,
        "research": research_combined
    })

    print("\nFinal Report:\n")
    print(state["report"])

    # STEP 4 - CRITIC CHAIN
    print("\n" + "=" * 50)
    print("STEP 4 - Critic is reviewing the report...")
    print("=" * 50)

    critic_input = limit_text(
        state["report"],
        max_chars=6500
    )

    state["feedback"] = critic_chain.invoke({
        "report": critic_input
    })

    print("\nCritic Report:\n")
    print(state["feedback"])

    return state


if __name__ == "__main__":

    topic = input("\nEnter a research topic: ")

    try:
        result = run_research_pipeline(topic)

        print("\nResearch pipeline completed successfully!")

    except Exception as e:
        print(f"\nResearch failed: {e}")

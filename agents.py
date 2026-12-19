import os
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from groq import RateLimitError

from tools import web_search, scrape_url

load_dotenv()


# ==========================================
# GROQ MODEL CONFIGURATION
# ==========================================

def get_llm():

    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Check your .env file."
        )

    return ChatGroq(
        model=model,
        groq_api_key=api_key,
        temperature=0,
        max_tokens=1200,
        max_retries=0,
        timeout=60,
    )


llm = get_llm()


# ==========================================
# 1. SEARCH AGENT
# ==========================================

def build_search_agent():

    return create_agent(
        model=llm,
        tools=[web_search],
    )


# ==========================================
# 2. READER AGENT
# ==========================================

def build_reader_agent():

    return create_agent(
        model=llm,
        tools=[scrape_url],
    )


# ==========================================
# 3. WRITER CHAIN
# ==========================================

writer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert research writer. "
        "Write clear, structured, factual research reports. "
        "Use only the supplied research. "
        "Do not invent facts, statistics, or sources."
    ),
    (
        "human",
        """Write a research report on the topic below.

Topic: {topic}

Research:
{research}

Use this structure:

1. Introduction
2. Key Findings (at least 3, if supported by research)
3. Conclusion
4. Sources (include available URLs)

Avoid repetition.
Be factual and concise.
Clearly identify missing information."""
    ),
])

writer_chain = writer_prompt | llm | StrOutputParser()


# ==========================================
# 4. CRITIC CHAIN
# ==========================================

critic_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a constructive research critic. "
        "Evaluate reports objectively and specifically. "
        "Do not invent factual errors or praise."
    ),
    (
        "human",
        """Evaluate this research report:

{report}

Use this exact format:

Score: X/10

Strengths:
- ...

Areas to Improve:
- ...

One line verdict:
..."""
    ),
])

critic_chain = critic_prompt | llm | StrOutputParser()


# ==========================================
# 5. HELPER FUNCTION
# ==========================================

def get_agent_response(response):

    if isinstance(response, dict):

        messages = response.get("messages", [])

        if messages:
            return messages[-1].content

    return str(response)


# ==========================================
# 6. SEARCH EXECUTION
# ==========================================

def run_search_agent(topic: str):

    try:

        if not topic or not topic.strip():
            return "Please provide a research topic."

        agent = build_search_agent()

        response = agent.invoke({
            "messages": [
                {
                    "role": "user",
                    "content": f"""
Research the following topic:

{topic}

Find relevant, reliable sources.
Summarize important findings.
Include source URLs.
Do not invent information.
"""
                }
            ]
        })

        return get_agent_response(response)

    except RateLimitError:

        return (
            "Groq API rate limit reached. "
            "Please try again after your quota resets."
        )

    except Exception as e:

        return f"Search failed: {str(e)}"


# ==========================================
# 7. READER EXECUTION
# ==========================================

def run_reader_agent(url: str):

    try:

        if not url or not url.strip():
            return "Please provide a URL."

        agent = build_reader_agent()

        response = agent.invoke({
            "messages": [
                {
                    "role": "user",
                    "content": f"""
Read and analyze this webpage:

{url}

Extract the main points, important facts,
and relevant information.

Do not invent information.
"""
                }
            ]
        })

        return get_agent_response(response)

    except RateLimitError:

        return (
            "Groq API rate limit reached. "
            "Please try again after your quota resets."
        )

    except Exception as e:

        return f"Reading failed: {str(e)}"


# ==========================================
# 8. REPORT GENERATION
# ==========================================

def generate_report(topic: str, research: str):

    try:

        if not research or not research.strip():
            return "No research content available."

        return writer_chain.invoke({
            "topic": topic,
            "research": research,
        })

    except RateLimitError:

        return (
            "Groq API rate limit reached. "
            "Please try again after your quota resets."
        )

    except Exception as e:

        return f"Report generation failed: {str(e)}"


# ==========================================
# 9. REPORT EVALUATION
# ==========================================

def evaluate_report(report: str):

    try:

        if not report or not report.strip():
            return "No report available for evaluation."

        return critic_chain.invoke({
            "report": report,
        })

    except RateLimitError:

        return (
            "Groq API rate limit reached. "
            "Please try again after your quota resets."
        )

    except Exception as e:

        return f"Report evaluation failed: {str(e)}"


# ==========================================
# 10. COMPLETE RESEARCH PIPELINE
# ==========================================

def run_research(topic: str):

    if not topic or not topic.strip():

        return {
            "research": None,
            "report": None,
            "evaluation": None,
            "error": "Please provide a research topic.",
        }

    try:

        # SEARCH

        research = run_search_agent(topic)

        if research.startswith("Search failed:") or research.startswith(
            "Groq API rate limit reached"
        ):

            return {
                "research": research,
                "report": None,
                "evaluation": None,
                "error": research,
            }

        # WRITE REPORT

        report = generate_report(topic, research)

        if report.startswith("Report generation failed:") or report.startswith(
            "Groq API rate limit reached"
        ):

            return {
                "research": research,
                "report": report,
                "evaluation": None,
                "error": report,
            }

        # EVALUATE REPORT

        evaluation = evaluate_report(report)

        if evaluation.startswith("Report evaluation failed:") or evaluation.startswith(
            "Groq API rate limit reached"
        ):

            return {
                "research": research,
                "report": report,
                "evaluation": evaluation,
                "error": evaluation,
            }

        return {
            "research": research,
            "report": report,
            "evaluation": evaluation,
            "error": None,
        }

    except RateLimitError:

        return {
            "research": None,
            "report": None,
            "evaluation": None,
            "error": "Groq API rate limit reached. Please try again later.",
        }

    except Exception as e:

        return {
            "research": None,
            "report": None,
            "evaluation": None,
            "error": f"Research pipeline failed: {str(e)}",
        }

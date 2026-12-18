
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import web_search, scrape_url
from dotenv import load_dotenv
import os

load_dotenv()

# Model setup
llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    temperature=0,
    max_tokens=1200,
    max_retries=5,
    timeout=60
)

# 1st agent - Search Agent
def build_search_agent():
    return create_agent(
        model=llm,
        tools=[web_search]
    )


# 2nd agent - Reader Agent
def build_reader_agent():
    return create_agent(
        model=llm,
        tools=[scrape_url]
    )


# Writer chain
writer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert research writer. "
        "Write clear, structured, factual research reports."
    ),
    (
        "human",
        """Write a research report on the topic below.

Topic: {topic}

Research:
{research}

Use this structure:
1. Introduction
2. Key Findings (at least 3)
3. Conclusion
4. Sources (include available URLs)

Avoid repetition. Be factual and concise."""
    ),
])

writer_chain = writer_prompt | llm | StrOutputParser()


# Critic chain
critic_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a constructive research critic. "
        "Evaluate reports objectively and specifically."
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


from langchain.tools import tool
import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient
import os
from dotenv import load_dotenv

load_dotenv()

# API configuration
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not TAVILY_API_KEY:
    try:
        import streamlit as st
        TAVILY_API_KEY = st.secrets.get("TAVILY_API_KEY")
    except Exception:
        pass

if not TAVILY_API_KEY:
    raise ValueError("TAVILY_API_KEY is missing.")

tavily = TavilyClient(api_key=TAVILY_API_KEY)


@tool
def web_search(query: str) -> str:
    """
    Search the web for recent and reliable information.
    Returns a maximum of 5 sources with titles, URLs and short snippets.
    """

    try:
        results = tavily.search(
            query=query,
            max_results=5,
            search_depth="basic"
        )

        output = []

        for result in results.get("results", []):

            title = result.get("title", "Untitled")
            url = result.get("url", "")
            content = result.get("content", "")[:250]

            output.append(
                f"Title: {title}\n"
                f"URL: {url}\n"
                f"Snippet: {content}"
            )

        if not output:
            return "No relevant search results found."

        return "\n\n---\n\n".join(output)

    except Exception as e:
        return f"Web search failed: {str(e)}"


@tool
def scrape_url(url: str) -> str:
    """
    Scrape a webpage and return cleaned, limited text content.
    """

    try:
        response = requests.get(
            url,
            timeout=12,
            headers={
                "User-Agent": "Mozilla/5.0"
            }
        )

        response.raise_for_status()

        # Parse webpage
        soup = BeautifulSoup(response.text, "html.parser")

        # Remove unnecessary elements
        for tag in soup([
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "aside",
            "form",
            "noscript",
            "svg"
        ]):
            tag.decompose()

        # Extract main content when available
        main_content = soup.find("main") or soup.find("article") or soup.body or soup

        text = main_content.get_text(
            separator=" ",
            strip=True
        )

        # Clean excessive whitespace
        text = " ".join(text.split())

        # Limit scraped content
        text = text[:2500]

        if not text:
            return "No readable webpage content found."

        return (
            f"Source URL: {url}\n"
            f"Extracted Content:\n{text}"
        )

    except requests.exceptions.Timeout:
        return "Scraping failed: Website request timed out."

    except requests.exceptions.RequestException as e:
        return f"Scraping failed: {str(e)}"

    except Exception as e:
        return f"Unexpected scraping error: {str(e)}"

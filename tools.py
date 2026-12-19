import os
import requests

from dotenv import load_dotenv
from bs4 import BeautifulSoup
from tavily import TavilyClient
from langchain.tools import tool

load_dotenv()


# ==========================================
# API CONFIGURATION
# ==========================================

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not TAVILY_API_KEY:
    try:
        import streamlit as st
        TAVILY_API_KEY = st.secrets.get("TAVILY_API_KEY")
    except Exception:
        pass

if not TAVILY_API_KEY:
    raise ValueError("TAVILY_API_KEY is missing. Check your .env or Streamlit secrets.")

tavily = TavilyClient(api_key=TAVILY_API_KEY)


# ==========================================
# WEB SEARCH TOOL
# ==========================================

@tool
def web_search(query: str) -> str:
    """
    Search the web for recent and reliable information.
    Returns a maximum of 5 sources with titles, URLs and short snippets.
    """

    try:

        if not query or not query.strip():
            return "Please provide a search query."

        results = tavily.search(
            query=query,
            max_results=5,
            search_depth="basic",
        )

        output = []

        for result in results.get("results", []):

            title = result.get("title", "Untitled")
            url = result.get("url", "")
            content = result.get("content", "")[:500]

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


# ==========================================
# WEBPAGE SCRAPER TOOL
# ==========================================

@tool
def scrape_url(url: str) -> str:
    """
    Scrape a webpage and return cleaned, limited text content.
    """

    try:

        if not url or not url.strip():
            return "Please provide a valid URL."

        if not url.startswith(("http://", "https://")):
            return "Invalid URL. Use HTTP or HTTPS."

        response = requests.get(
            url,
            timeout=12,
            headers={
                "User-Agent": "Mozilla/5.0"
            },
        )

        response.raise_for_status()

        soup = BeautifulSoup(
            response.text,
            "html.parser",
        )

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
            "svg",
        ]):

            tag.decompose()

        # Extract main content

        main_content = (
            soup.find("main")
            or soup.find("article")
            or soup.body
            or soup
        )

        text = main_content.get_text(
            separator=" ",
            strip=True,
        )

        # Clean whitespace

        text = " ".join(text.split())

        # Limit extracted content

        text = text[:5000]

        if not text:
            return "No readable webpage content found."

        return (
            f"Source URL: {url}\n\n"
            f"Extracted Content:\n{text}"
        )

    except requests.exceptions.Timeout:

        return "Scraping failed: Website request timed out."

    except requests.exceptions.RequestException as e:

        return f"Scraping failed: {str(e)}"

    except Exception as e:

        return f"Unexpected scraping error: {str(e)}"

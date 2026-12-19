import streamlit as st
import time

from pipeline import run_research_pipeline


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ResearchMind AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: #0b0f19;
        color: #e5e7eb;
    }

    section[data-testid="stSidebar"] {
        background: #111827;
        border-right: 1px solid #263244;
    }

    .main-title {
        font-size: 42px;
        font-weight: 800;
        color: #f9fafb;
        margin-bottom: 5px;
    }

    .subtitle {
        color: #9ca3af;
        font-size: 15px;
        margin-bottom: 30px;
    }

    .result-card {
        background: #151e2e;
        border: 1px solid #29364a;
        border-radius: 12px;
        padding: 22px;
        margin-bottom: 18px;
    }

    .result-heading {
        color: #60a5fa;
        font-size: 19px;
        font-weight: 700;
        margin-bottom: 12px;
    }

    .status-box {
        background: #111827;
        border: 1px solid #263244;
        border-radius: 10px;
        padding: 15px;
        margin-bottom: 10px;
    }

    .stTextInput input {
        background: #151e2e;
        color: white;
        border: 1px solid #374151;
        border-radius: 8px;
    }

    .stButton button {
        background: #2563eb;
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 10px 20px;
    }

    .stButton button:hover {
        background: #1d4ed8;
        color: white;
    }

    div[data-testid="stExpander"] {
        background: #151e2e;
        border: 1px solid #29364a;
        border-radius: 10px;
    }

    .footer {
        color: #6b7280;
        text-align: center;
        font-size: 12px;
        margin-top: 50px;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# SESSION STATE
# ==========================================

if "research_result" not in st.session_state:
    st.session_state.research_result = None

if "research_topic" not in st.session_state:
    st.session_state.research_topic = ""


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:
    st.markdown("## 🧠 ResearchMind")
    st.caption("AI-powered research assistant")

    st.divider()

    st.markdown("### ⚙️ About")
    st.write(
        "ResearchMind uses AI agents to search the web, "
        "read sources, generate reports, and evaluate research quality."
    )

    st.divider()

    st.markdown("### 🔬 Research Pipeline")

    st.markdown("""
    - 🔎 Web Search Agent
    - 📖 Reader Agent
    - ✍️ Writer Agent
    - 🧪 Critic Agent
    """)

    st.divider()

    if st.button("🗑️ Clear Results", use_container_width=True):
        st.session_state.research_result = None
        st.session_state.research_topic = ""
        st.rerun()


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">ResearchMind AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Your intelligent multi-agent research assistant. '
    'Search, analyze, write, and evaluate.'
    '</div>',
    unsafe_allow_html=True
)


# ==========================================
# RESEARCH INPUT
# ==========================================

st.markdown("### 🔍 Start Your Research")

topic = st.text_input(
    "Enter your research topic",
    placeholder="Example: Impact of Generative AI on Education",
    value=st.session_state.research_topic
)

start_research = st.button(
    "🚀 Start Research",
    use_container_width=True
)


# ==========================================
# RUN RESEARCH
# ==========================================

if start_research:

    if not topic.strip():
        st.warning("Please enter a research topic.")

    else:
        st.session_state.research_topic = topic.strip()
        st.session_state.research_result = None

        progress_bar = st.progress(0)
        status = st.empty()

        try:
            status.info("🔎 Starting research pipeline...")

            progress_bar.progress(10)

            status.info("🤖 Running search, reader, writer, and critic agents...")

            result = run_research_pipeline(topic.strip())

            progress_bar.progress(100)

            if not isinstance(result, dict):
                raise ValueError(
                    "The research pipeline did not return a valid result."
                )

            if result.get("error"):
                st.session_state.research_result = result
                status.error(f"Research failed: {result['error']}")

            else:
                st.session_state.research_result = result
                status.success("✅ Research completed successfully!")

        except Exception as e:
            status.error(f"Research failed: {str(e)}")

        finally:
            time.sleep(0.5)
            progress_bar.empty()


# ==========================================
# DISPLAY RESULTS
# ==========================================

result = st.session_state.research_result

if result:

    st.divider()

    st.markdown("## 📊 Research Results")

    st.markdown(f"**Topic:** {st.session_state.research_topic}")

    if result.get("error"):
        st.error(result["error"])

    else:

        # ----------------------------------
        # RESEARCH REPORT
        # ----------------------------------

        report = result.get("report", "")

        if report:
            with st.container(border=True):
                st.markdown("### ✍️ Research Report")
                st.markdown(report)

                st.download_button(
                    label="⬇️ Download Research Report",
                    data=report,
                    file_name="research_report.md",
                    mime="text/markdown"
                )
        else:
            st.warning("No research report was generated.")

        # ----------------------------------
        # CRITIC FEEDBACK
        # ----------------------------------

        feedback = result.get("feedback", "")

        if feedback:
            with st.container(border=True):
                st.markdown("### 🧪 Critic Evaluation")
                st.markdown(feedback)

        # ----------------------------------
        # SEARCH RESULTS
        # ----------------------------------

        search_results = result.get("search_results", "")

        if search_results:
            with st.expander("🔎 View Search Results"):
                st.markdown(search_results)

        # ----------------------------------
        # SCRAPED CONTENT
        # ----------------------------------

        scraped_content = result.get("scraped_content", "")

        if scraped_content:
            with st.expander("📖 View Scraped Content"):
                st.markdown(scraped_content)


# ==========================================
# EMPTY STATE
# ==========================================

if not result:
    st.markdown("""
    <div class="result-card">
        <div class="result-heading">👋 Welcome to ResearchMind</div>
        <p style="color:#9ca3af;">
            Enter a topic above to start your AI-powered research.
            Your agents will work together to produce a structured
            research report and evaluate its quality.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    ResearchMind AI • Powered by LangChain, Groq & Tavily
</div>
""", unsafe_allow_html=True)

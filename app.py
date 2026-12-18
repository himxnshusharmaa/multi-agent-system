
import streamlit as st

from agents import (
    build_search_agent,
    build_reader_agent,
    writer_chain,
    critic_chain
)

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="ResearchMind | AI Research Agent",
    page_icon="🔬",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap');

.stApp {
    background: #0a0a0f;
    color: #e8e4dc;
}

.block-container {
    max-width: 1200px;
    padding: 2rem 3rem 4rem;
}

#MainMenu, footer, header {
    visibility: hidden;
}

.hero {
    text-align: center;
    padding: 3rem 0 2rem;
}

.hero-eyebrow {
    color: #ff8c32;
    font-family: 'DM Mono', monospace;
    letter-spacing: 4px;
    font-size: 12px;
    margin-bottom: 15px;
}

.hero h1 {
    font-family: 'Syne', sans-serif;
    font-size: 65px;
    font-weight: 800;
    color: #f0ebe0;
}

.hero h1 span {
    color: #ff8c32;
}

.hero p {
    color: #a09890;
    font-size: 16px;
}

.divider {
    height: 1px;
    background: linear-gradient(
        90deg,
        transparent,
        rgba(255,140,50,0.4),
        transparent
    );
    margin: 30px 0;
}

.section-heading {
    font-family: 'Syne', sans-serif;
    font-size: 23px;
    font-weight: 700;
    margin-bottom: 20px;
    color: #f0ebe0;
}

.step-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 13px;
    padding: 20px;
    margin-bottom: 13px;
}

.step-card.active {
    border-color: #ff8c32;
    background: rgba(255,140,50,0.05);
}

.step-card.done {
    border-color: rgba(80,200,120,0.4);
}

.step-title {
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    color: #f0ebe0;
}

.step-desc {
    color: #8d857d;
    font-size: 13px;
    margin-top: 7px;
}

.step-status {
    float: right;
    font-family: 'DM Mono', monospace;
    font-size: 11px;
}

.waiting { color: #666; }
.running { color: #ff8c32; }
.completed { color: #50c878; }

.report-panel, .feedback-panel {
    background: rgba(255,255,255,0.025);
    border-radius: 14px;
    padding: 25px;
    margin-top: 20px;
}

.report-panel {
    border: 1px solid rgba(255,140,50,0.3);
}

.feedback-panel {
    border: 1px solid rgba(80,200,120,0.3);
}

.panel-label {
    font-family: 'DM Mono', monospace;
    font-size: 12px;
    letter-spacing: 2px;
    margin-bottom: 20px;
    border-bottom: 1px solid rgba(255,255,255,0.1);
    padding-bottom: 12px;
}

.orange { color: #ff8c32; }
.green { color: #50c878; }

.stTextInput input {
    background: #15151d !important;
    color: white !important;
    border: 1px solid rgba(255,140,50,0.3) !important;
    border-radius: 10px !important;
}

.stButton button {
    background: linear-gradient(135deg,#ff8c32,#ff5a1a);
    color: #0a0a0f;
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    border: none;
    border-radius: 10px;
    min-height: 45px;
}

.stButton button:hover {
    background: #ff9d50;
    color: #0a0a0f;
}

.stSpinner {
    color: #ff8c32 !important;
}

.notice {
    text-align: center;
    color: #605850;
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    margin-top: 60px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "results" not in st.session_state:
    st.session_state.results = {}

if "topic" not in st.session_state:
    st.session_state.topic = ""


# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------

st.html("""
<div class="hero">

    <div class="hero-eyebrow">
        MULTI-AGENT AI SYSTEM
    </div>

    <h1>Research<span>Mind</span></h1>

    <p>
        Four specialized AI agents collaborate to search,
        scrape, write and critique your research.
    </p>

</div>

<div class="divider"></div>
""")


# --------------------------------------------------
# INPUT SECTION
# --------------------------------------------------

col1, col2 = st.columns([5, 4], gap="large")

with col1:

    st.html(
        '<div class="section-heading">Start your research</div>'
    )

    topic = st.text_input(
        "RESEARCH TOPIC",
        placeholder="e.g. Artificial Intelligence, Minecraft, Quantum Computing",
        key="topic_input"
    )

    run_button = st.button(
        "⚡ Run Research Pipeline",
        use_container_width=True
    )

    st.caption("Powered by Groq + Tavily + LangChain")


# --------------------------------------------------
# PIPELINE DISPLAY
# --------------------------------------------------

steps = [
    ("search", "01", "Search Agent", "Gathers information using Tavily"),
    ("reader", "02", "Reader Agent", "Scrapes relevant websites"),
    ("writer", "03", "Writer Chain", "Creates a detailed research report"),
    ("critic", "04", "Critic Chain", "Reviews and evaluates the report")
]

with col2:

    st.html(
        '<div class="section-heading">Pipeline</div>'
    )

    pipeline_placeholder = st.empty()


def render_pipeline(current_step=None, completed=None):

    completed = completed or []

    with pipeline_placeholder.container():

        for key, number, title, desc in steps:

            if key in completed:
                status = "✓ DONE"
                css = "completed"
                card = "done"

            elif key == current_step:
                status = "● RUNNING"
                css = "running"
                card = "active"

            else:
                status = "WAITING"
                css = "waiting"
                card = ""

            st.html(f"""
            <div class="step-card {card}">

                <span class="step-status {css}">
                    {status}
                </span>

                <div class="step-title">
                    {number} &nbsp; {title}
                </div>

                <div class="step-desc">
                    {desc}
                </div>

            </div>
            """)


render_pipeline()


# --------------------------------------------------
# RUN RESEARCH PIPELINE
# --------------------------------------------------

if run_button:

    if not topic.strip():

        st.warning("Please enter a research topic.")

    else:

        st.session_state.results = {}

        results = {}

        st.html('<div class="divider"></div>')

        st.html(
            '<div class="section-heading">Research Progress</div>'
        )

        progress = st.progress(0)

        status_box = st.empty()

        try:

            # STEP 1: SEARCH AGENT

            render_pipeline(current_step="search")

            status_box.info("🔍 Search Agent is searching the web...")

            search_agent = build_search_agent()

            search_result = search_agent.invoke({
                "messages": [
                    ("user",
                     f"Find recent, reliable and detailed information about: {topic}")
                ]
            })

            results["search"] = search_result["messages"][-1].content

            progress.progress(25)

            render_pipeline(completed=["search"])


            # STEP 2: READER AGENT

            render_pipeline(
                current_step="reader",
                completed=["search"]
            )

            status_box.info("📄 Reader Agent is scraping websites...")

            reader_agent = build_reader_agent()

            reader_result = reader_agent.invoke({
                "messages": [
                    ("user",
                     f"""
                     Based on these search results about '{topic}',
                     select the most relevant URLs and scrape
                     them for detailed information.

                     Search Results:
                     {results['search'][:8000]}
                     """)
                ]
            })

            results["reader"] = reader_result["messages"][-1].content

            progress.progress(50)

            render_pipeline(completed=["search", "reader"])


            # STEP 3: WRITER CHAIN

            render_pipeline(
                current_step="writer",
                completed=["search", "reader"]
            )

            status_box.info("✍️ Writer is preparing your research report...")

            research = f"""
            SEARCH RESULTS:

            {results['search']}

            SCRAPED CONTENT:

            {results['reader']}
            """

            results["writer"] = writer_chain.invoke({
                "topic": topic,
                "research": research
            })

            progress.progress(75)

            render_pipeline(
                completed=["search", "reader", "writer"]
            )


            # STEP 4: CRITIC CHAIN

            render_pipeline(
                current_step="critic",
                completed=["search", "reader", "writer"]
            )

            status_box.info("🧐 Critic is reviewing your report...")

            results["critic"] = critic_chain.invoke({
                "report": results["writer"]
            })

            progress.progress(100)

            render_pipeline(
                completed=["search", "reader", "writer", "critic"]
            )

            status_box.success("Research completed successfully!")

            st.session_state.results = results
            st.session_state.topic = topic

        except Exception as e:

            status_box.error(f"Research failed: {str(e)}")

            st.error(
                "Something went wrong. Check your API keys, "
                "model availability and terminal traceback."
            )


# --------------------------------------------------
# RESULTS SECTION
# --------------------------------------------------

r = st.session_state.results

if r:

    st.html('<div class="divider"></div>')

    st.html(
        '<div class="section-heading">Research Results</div>'
    )

    st.caption(f"Topic: {st.session_state.topic}")


    # SEARCH RESULTS

    if "search" in r:

        with st.expander("🔍 Search Agent Results"):

            st.markdown(r["search"])


    # SCRAPED CONTENT

    if "reader" in r:

        with st.expander("📄 Reader Agent - Scraped Content"):

            st.markdown(r["reader"])


    # FINAL REPORT

    if "writer" in r:

        st.html("""
        <div class="report-panel">

            <div class="panel-label orange">
                📝 FINAL RESEARCH REPORT
            </div>

        </div>
        """)

        st.markdown(r["writer"])

        st.download_button(
            label="⬇ Download Research Report",
            data=r["writer"],
            file_name="research_report.md",
            mime="text/markdown"
        )


    # CRITIC FEEDBACK

    if "critic" in r:

        st.html("""
        <div class="feedback-panel">

            <div class="panel-label green">
                🧐 CRITIC FEEDBACK
            </div>

        </div>
        """)

        st.markdown(r["critic"])


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.html("""
<div class="notice">

    RESEARCHMIND · POWERED BY GROQ · LANGCHAIN · TAVILY

</div>
""")

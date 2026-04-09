# ── IMPORTS ───────────────────────────────────────
import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
from dotenv import load_dotenv
import os

# ── LOAD ENVIRONMENT VARIABLES ────────────────────
load_dotenv()
# ↑ reads .env file and loads all variables

API_KEY = os.getenv("NEWS_API_KEY")
# ↑ NewsAPI key from .env file

HF_API_TOKEN = os.getenv("HF_API_TOKEN")
# ↑ Hugging Face token from .env file

# ── API SETTINGS ──────────────────────────────────
BASE_URL = "https://newsapi.org/v2/everything"
# ↑ NewsAPI endpoint

HF_API_URL = "https://api-inference.huggingface.co/models/distilbert-base-uncased-finetuned-sst-2-english"
# ↑ Hugging Face BERT model URL
# ↑ BERT runs on their servers
# ↑ we just send text and get result

HF_HEADERS = {"Authorization": f"Bearer {HF_API_TOKEN}"}
# ↑ proves we have permission to use the API

# ── PAGE CONFIGURATION ────────────────────────────
st.set_page_config(
    page_title="Financial News Sentiment Analyser",
    page_icon="📊",
    layout="wide"
    # ↑ wide layout uses full screen width
)

# ── HELPER FUNCTIONS ──────────────────────────────
def fetch_news(company, num=50):
    # Fetches latest news for any company
    params = {
        "q": company,
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": num,
        "apiKey": API_KEY
    }
    response = requests.get(BASE_URL, params=params)
    # ↑ sends GET request to NewsAPI
    data = response.json()
    # ↑ converts response to dictionary
    if data["status"] == "ok":
        return data["articles"]
    return []

def extract_articles(articles):
    # Extracts and cleans useful fields
    # from raw API response
    clean = []
    for article in articles:
        if article["title"] is None:
            continue
        if article["description"] is None:
            continue
        try:
            article["title"].encode('ascii')
            # ↑ skip non English articles
        except UnicodeEncodeError:
            continue
        clean.append({
            "title": article["title"],
            "description": article["description"] or "",
            "source": article["source"]["name"],
            "published_at": article["publishedAt"][:10],
            "url": article["url"]
        })
    return clean

def is_relevant(article, company):
    # Checks if article is actually about
    # the company we searched for
    title = article["title"].lower()
    desc = article["description"].lower()
    company = company.lower()
    return company in title or company in desc

def analyse_sentiment(text):
    # Calls Hugging Face API to analyse
    # sentiment of given text using BERT
    # runs on HF servers — no local model needed!

    text = text[:512]
    # ↑ BERT has 512 token limit

    payload = {"inputs": text}
    # ↑ text we want to analyse

    response = requests.post(
        HF_API_URL,
        headers=HF_HEADERS,
        json=payload
    )
    # ↑ POST request to Hugging Face API
    # ↑ they run BERT and send back result

    result = response.json()
    # ↑ convert response to dictionary

    # Handle API errors gracefully
    if isinstance(result, dict) and "error" in result:
        # ↑ if error key exists something went wrong
        return "POSITIVE", 50.0
        # ↑ return neutral default on error

    # Get highest scoring sentiment label
    scores = result[0]
    # ↑ list of label and score pairs

    best = max(scores, key=lambda x: x['score'])
    # ↑ find label with highest confidence score

    label = best['label']
    # ↑ POSITIVE or NEGATIVE

    score = round(best['score'] * 100, 1)
    # ↑ convert to percentage

    return label, score

# ── MAIN APP ──────────────────────────────────────
st.title("Financial News Sentiment Analyser")
st.markdown("Analyse real-time news sentiment for any stock or company using BERT")
st.markdown("---")

# ── SIDEBAR ───────────────────────────────────────
st.sidebar.header("Settings")

company = st.sidebar.text_input(
    "Enter Company or Stock Name",
    value="Tesla",
    placeholder="e.g. Apple, Google, TCS, Infosys"
)
# ↑ user types company name here

num_articles = st.sidebar.slider(
    "Number of articles to fetch",
    min_value=10,
    max_value=100,
    value=50,
    step=10
)
# ↑ slider to choose number of articles

analyse_button = st.sidebar.button(
    "Analyse News",
    type="primary",
    use_container_width=True
)
# ↑ clicking this starts the analysis

st.sidebar.markdown("---")
st.sidebar.markdown("""
**About this app**

This app fetches real-time financial news
and analyses sentiment using DistilBERT —
a state of the art NLP model.

**Tech Stack**
- NewsAPI
- Hugging Face DistilBERT
- Plotly Charts
- Streamlit

**Developer:** Md Shahid Pasha
""")

# ── ANALYSIS ──────────────────────────────────────
if analyse_button:
    # only runs when button is clicked

    if not company:
        st.error("Please enter a company name!")
    else:
        # Step 1 — Fetch news
        with st.spinner(f"Fetching news for {company}..."):
            articles = fetch_news(company, num_articles)
            # ↑ st.spinner shows loading animation
            # ↑ while code inside runs

        if not articles:
            st.error("No articles found! Check your API key.")
        else:
            # Step 2 — Clean and filter
            with st.spinner("Processing articles..."):
                clean = extract_articles(articles)
                df = pd.DataFrame(clean)

                relevant = [
                    a for a in df.to_dict('records')
                    if is_relevant(a, company)
                ]
                df_relevant = pd.DataFrame(relevant)

            if len(df_relevant) == 0:
                st.warning("No relevant articles found!")
            else:
                # Step 3 — Analyse sentiment
                with st.spinner("Analysing sentiment with BERT..."):
                    results = []
                    for _, row in df_relevant.iterrows():
                        text = row['title'] + ". " + row['description']
                        label, score = analyse_sentiment(text)
                        results.append({
                            "title": row['title'],
                            "source": row['source'],
                            "date": row['published_at'],
                            "sentiment": label,
                            "confidence": score,
                            "url": row['url']
                        })
                    df_results = pd.DataFrame(results)

                # Step 4 — Calculate metrics
                positive_count = len(df_results[
                    df_results['sentiment'] == 'POSITIVE'])
                negative_count = len(df_results[
                    df_results['sentiment'] == 'NEGATIVE'])
                total = len(df_results)
                positive_pct = round(
                    positive_count / total * 100, 1)
                negative_pct = round(
                    negative_count / total * 100, 1)
                avg_confidence = round(
                    df_results['confidence'].mean(), 1)

                # Determine overall signal
                if positive_pct > 60:
                    overall = "BULLISH"
                    suggestion = "BUY"
                elif negative_pct > 60:
                    overall = "BEARISH"
                    suggestion = "SELL"
                else:
                    overall = "NEUTRAL"
                    suggestion = "HOLD"

                # Step 5 — Show metric cards
                st.subheader(
                    f"Sentiment Report for {company}")
                col1,col2,col3,col4,col5 = st.columns(5)
                col1.metric("Total Articles", total)
                col2.metric("Positive",
                    f"{positive_count} ({positive_pct}%)")
                col3.metric("Negative",
                    f"{negative_count} ({negative_pct}%)")
                col4.metric("Avg Confidence",
                    f"{avg_confidence}%")
                col5.metric("Suggestion", suggestion)

                st.markdown("---")

                # Step 6 — Show charts
                col_left, col_right = st.columns(2)

                with col_left:
                    # Donut chart
                    fig1 = go.Figure(data=[go.Pie(
                        labels=['Positive', 'Negative'],
                        values=[positive_count,
                                negative_count],
                        hole=0.4,
                        marker_colors=[
                            '#2ecc71', '#e74c3c'],
                        textinfo='label+percent',
                        textfont_size=13
                    )])
                    fig1.update_layout(
                        title='Sentiment Distribution',
                        height=380)
                    st.plotly_chart(fig1,
                        use_container_width=True)

                with col_right:
                    # Confidence bar chart
                    bar_colors = [
                        '#2ecc71' if s == 'POSITIVE'
                        else '#e74c3c'
                        for s in df_results['sentiment']
                    ]
                    fig2 = go.Figure(data=[go.Bar(
                        x=df_results['title'].str[:30],
                        y=df_results['confidence'],
                        marker_color=bar_colors,
                        text=df_results['confidence'],
                        texttemplate='%{text:.1f}%',
                        textposition='outside'
                    )])
                    fig2.update_layout(
                        title='Confidence by Article',
                        height=380,
                        xaxis_tickangle=-45,
                        xaxis_tickfont_size=8,
                        yaxis_range=[0, 120])
                    st.plotly_chart(fig2,
                        use_container_width=True)

                st.markdown("---")

                # Step 7 — Show article details
                st.subheader("Article Details")

                for _, row in df_results.iterrows():
                    color = "green" \
                        if row['sentiment'] == 'POSITIVE' \
                        else "red"
                    label = row['sentiment']

                    st.markdown(f"**{row['title']}**")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.markdown(
                        f"Sentiment: :{color}[{label}]")
                    c2.markdown(
                        f"Confidence: {row['confidence']}%")
                    c3.markdown(
                        f"Source: {row['source']}")
                    c4.markdown(
                        f"Date: {row['date']}")
                    st.markdown(
                        f"[Read full article]({row['url']})")
                    st.markdown("---")

else:
    # Default screen before analysis
    st.info("Enter a company name in the sidebar and click Analyse News to get started!")
    st.subheader("Example companies to try:")
    examples = st.columns(4)
    examples[0].markdown("- Tesla")
    examples[1].markdown("- Apple")
    examples[2].markdown("- TCS")
    examples[3].markdown("- Infosys")
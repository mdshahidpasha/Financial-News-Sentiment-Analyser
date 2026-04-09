# ── IMPORTS ───────────────────────────────────────
import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
from dotenv import load_dotenv
import os

# ── LOAD ENVIRONMENT VARIABLES ────────────────────
load_dotenv()
API_KEY = os.getenv("NEWS_API_KEY")
HF_API_TOKEN = os.getenv("HF_API_TOKEN")

# ── API SETTINGS ──────────────────────────────────
BASE_URL = "https://newsapi.org/v2/everything"

# FinBERT — BERT model trained on financial news!
# Much better than general BERT for stock news
HF_API_URL = "https://router.huggingface.co/hf-inference/models/ProsusAI/finbert"
# ↑ ProsusAI/finbert is specifically trained
# ↑ on financial news sentences
# ↑ understands words like bearish, rally, crash

HF_HEADERS = {
    "Authorization": f"Bearer {HF_API_TOKEN}"
}
# ↑ token proves we have API access

# ── PAGE CONFIGURATION ────────────────────────────
st.set_page_config(
    page_title="Financial News Sentiment Analyser",
    page_icon="📊",
    layout="wide"
)

# ── HELPER FUNCTIONS ──────────────────────────────
def fetch_news(company, num=50):
    params = {
        "q": company,
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": num,
        "apiKey": API_KEY
    }
    response = requests.get(BASE_URL, params=params)
    data = response.json()
    if data["status"] == "ok":
        return data["articles"]
    return []

def extract_articles(articles):
    clean = []
    for article in articles:
        if article["title"] is None:
            continue
        if article["description"] is None:
            continue
        try:
            article["title"].encode('ascii')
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
    title = article["title"].lower()
    desc = article["description"].lower()
    company = company.lower()
    return company in title or company in desc

def analyse_sentiment(text):
    # Calls FinBERT API on Hugging Face servers
    # FinBERT is BERT fine-tuned on financial news
    # gives positive, negative, neutral labels

    text = text[:512]
    # ↑ BERT token limit

    payload = {"inputs": text}

    try:
        response = requests.post(
            HF_API_URL,
            headers=HF_HEADERS,
            json=payload,
            timeout=10
            # ↑ timeout after 10 seconds
            # ↑ prevents app from hanging
        )

        if response.status_code == 200:
            result = response.json()
            # ↑ result is list of label+score pairs

            scores = result[0]
            # ↑ get first item from outer list

            best = max(scores,
                      key=lambda x: x['score'])
            # ↑ find label with highest score

            label = best['label'].upper()
            # ↑ convert to uppercase
            # ↑ positive → POSITIVE

            score = round(best['score'] * 100, 1)
            # ↑ convert to percentage

            return label, score

        else:
            # API call failed — use neutral default
            return "NEUTRAL", 50.0

    except Exception as e:
        # Network error — use neutral default
        return "NEUTRAL", 50.0

# ── MAIN APP ──────────────────────────────────────
st.title("Financial News Sentiment Analyser")
st.markdown(
    "Analyse real-time financial news sentiment "
    "for any stock using FinBERT — a BERT model "
    "trained on financial news.")
st.markdown("---")

# ── SIDEBAR ───────────────────────────────────────
st.sidebar.header("Settings")

company = st.sidebar.text_input(
    "Enter Company or Stock Name",
    value="Tesla",
    placeholder="e.g. Apple, Google, TCS, Infosys"
)

num_articles = st.sidebar.slider(
    "Number of articles to fetch",
    min_value=10,
    max_value=100,
    value=50,
    step=10
)

analyse_button = st.sidebar.button(
    "Analyse News",
    type="primary",
    use_container_width=True
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
**About this app**

Fetches real-time financial news and analyses
sentiment using FinBERT — a BERT model
specifically trained on financial news.

**Tech Stack**
- NewsAPI (real-time news)
- FinBERT (Hugging Face)
- Plotly Charts
- Streamlit

**Developer:** Md Shahid Pasha
""")

# ── ANALYSIS ──────────────────────────────────────
if analyse_button:

    if not company:
        st.error("Please enter a company name!")
    else:
        # Step 1 — Fetch news
        with st.spinner(
                f"Fetching latest news for "
                f"'{company}'..."):
            articles = fetch_news(
                company, num_articles)

        if not articles:
            st.error(
                "No articles found! "
                "Check your API key.")
        else:
            # Step 2 — Clean and filter
            with st.spinner(
                    "Processing and filtering "
                    "articles..."):
                clean = extract_articles(articles)
                df = pd.DataFrame(clean)
                relevant = [
                    a for a in df.to_dict('records')
                    if is_relevant(a, company)
                ]
                df_relevant = pd.DataFrame(relevant)

            if len(df_relevant) == 0:
                st.warning(
                    "No relevant articles found! "
                    "Try a different company name.")
            else:
                # Step 3 — Analyse with FinBERT
                progress = st.progress(0)
                # ↑ progress bar shows analysis progress
                status = st.empty()
                # ↑ empty placeholder for status text

                results = []
                total_articles = len(df_relevant)

                for idx, (_, row) in enumerate(
                        df_relevant.iterrows()):

                    # Update progress bar
                    progress.progress(
                        (idx + 1) / total_articles)
                    status.text(
                        f"Analysing article "
                        f"{idx+1} of {total_articles}...")

                    text = (row['title'] + ". "
                           + row['description'])
                    label, score = analyse_sentiment(
                        text)

                    results.append({
                        "title": row['title'],
                        "source": row['source'],
                        "date": row['published_at'],
                        "sentiment": label,
                        "confidence": score,
                        "url": row['url']
                    })

                # Clear progress indicators
                progress.empty()
                status.empty()

                df_results = pd.DataFrame(results)

                # Step 4 — Calculate metrics
                positive_count = len(df_results[
                    df_results['sentiment']=='POSITIVE'])
                negative_count = len(df_results[
                    df_results['sentiment']=='NEGATIVE'])
                neutral_count = len(df_results[
                    df_results['sentiment']=='NEUTRAL'])
                total = len(df_results)
                positive_pct = round(
                    positive_count/total*100, 1)
                negative_pct = round(
                    negative_count/total*100, 1)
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

                # Step 5 — Metric cards
                st.subheader(
                    f"Sentiment Report — {company}")
                c1,c2,c3,c4,c5,c6 = st.columns(6)
                c1.metric("Articles", total)
                c2.metric("Positive",
                    f"{positive_count} ({positive_pct}%)")
                c3.metric("Negative",
                    f"{negative_count} ({negative_pct}%)")
                c4.metric("Neutral",
                    f"{neutral_count}")
                c5.metric("Avg Confidence",
                    f"{avg_confidence}%")
                c6.metric("Suggestion", suggestion)

                st.markdown("---")

                # Step 6 — Charts
                col_left, col_right = st.columns(2)

                with col_left:
                    fig1 = go.Figure(data=[go.Pie(
                        labels=[
                            'Positive',
                            'Negative',
                            'Neutral'],
                        values=[
                            positive_count,
                            negative_count,
                            neutral_count],
                        hole=0.4,
                        marker_colors=[
                            '#2ecc71',
                            '#e74c3c',
                            '#f39c12'],
                        textinfo='label+percent',
                        textfont_size=13
                    )])
                    fig1.update_layout(
                        title='Sentiment Distribution',
                        height=380)
                    st.plotly_chart(fig1,
                        use_container_width=True)

                with col_right:
                    bar_colors = []
                    for s in df_results['sentiment']:
                        if s == 'POSITIVE':
                            bar_colors.append('#2ecc71')
                        elif s == 'NEGATIVE':
                            bar_colors.append('#e74c3c')
                        else:
                            bar_colors.append('#f39c12')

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

                # Step 7 — Article details
                st.subheader("Article Details")

                for _, row in df_results.iterrows():
                    if row['sentiment'] == 'POSITIVE':
                        color = "green"
                    elif row['sentiment'] == 'NEGATIVE':
                        color = "red"
                    else:
                        color = "orange"

                    st.markdown(
                        f"**{row['title']}**")
                    c1,c2,c3,c4 = st.columns(4)
                    c1.markdown(
                        f"Sentiment: "
                        f":{color}[{row['sentiment']}]")
                    c2.markdown(
                        f"Confidence: "
                        f"{row['confidence']}%")
                    c3.markdown(
                        f"Source: {row['source']}")
                    c4.markdown(
                        f"Date: {row['date']}")
                    st.markdown(
                        f"[Read full article]"
                        f"({row['url']})")
                    st.markdown("---")

else:
    st.info(
        "Enter a company name in the sidebar "
        "and click Analyse News to get started!")
    st.subheader("Example companies to try:")
    ex = st.columns(4)
    ex[0].markdown("- Tesla")
    ex[1].markdown("- Apple")
    ex[2].markdown("- TCS")
    ex[3].markdown("- Infosys")
import streamlit as st
import pandas as pd
import numpy as np
from textblob import TextBlob
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import re

# Page config
st.set_page_config(
    page_title="🎭 Sentiment Analyzer",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for attractive UI
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        color: white;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #74b9ff, #0984e3);
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        color: white;
        margin: 0.5rem 0;
    }
    .stTextArea textarea {
        border-radius: 10px;
        border: 2px solid #ddd;
    }
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
</style>
""", unsafe_allow_html=True)

# Helper functions
def clean_text(text):
    """Clean and preprocess text"""
    text = re.sub(r'http\S+', '', text)  # Remove URLs
    text = re.sub(r'@\w+', '', text)     # Remove mentions
    text = re.sub(r'#\w+', '', text)     # Remove hashtags
    text = re.sub(r'\d+', '', text)      # Remove numbers
    return text.strip()

def get_sentiment(text):
    """Get sentiment polarity and subjectivity"""
    blob = TextBlob(text)
    return blob.sentiment.polarity, blob.sentiment.subjectivity

def classify_sentiment(polarity):
    """Classify sentiment based on polarity"""
    if polarity > 0.1:
        return "Positive 😊"
    elif polarity < -0.1:
        return "Negative 😢"
    else:
        return "Neutral 😐"

def get_sentiment_color(sentiment):
    """Get color for sentiment"""
    if "Positive" in sentiment:
        return "#2ecc71"
    elif "Negative" in sentiment:
        return "#e74c3c"
    else:
        return "#f39c12"

# Main app
def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🎭 Public Sentiment Analyzer</h1>
        <p>Analyze emotions and opinions in text using Natural Language Processing</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 🔧 Analysis Options")
        analysis_type = st.selectbox(
            "Choose Analysis Type:",
            ["Single Text", "Multiple Texts", "Sample Data"]
        )
        
        st.markdown("### 📊 Visualization Options")
        show_wordcloud = st.checkbox("Show Word Cloud", True)
        show_metrics = st.checkbox("Show Detailed Metrics", True)
        
        st.markdown("### 📝 About")
        st.info("""
        This tool uses **TextBlob** for sentiment analysis:
        - **Polarity**: -1 (negative) to +1 (positive)
        - **Subjectivity**: 0 (objective) to 1 (subjective)
        """)
    
    # Create tabs for better organization
    tab1, tab2, tab3 = st.tabs(["🔍 Analyze", "📊 Results", "💡 Examples"])
    
    with tab1:
        if analysis_type == "Single Text":
            single_text_analysis()
        elif analysis_type == "Multiple Texts":
            multiple_text_analysis()
        else:
            sample_data_analysis()
    
    with tab2:
        if 'results_df' in st.session_state and not st.session_state.results_df.empty:
            display_results()
        else:
            st.info("👆 Analyze some text first to see results here!")
    
    with tab3:
        show_examples()

def single_text_analysis():
    """Analyze single text input"""
    st.subheader("🔍 Single Text Analysis")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        user_input = st.text_area(
            "Enter text to analyze:",
            placeholder="Type or paste your text here... (tweets, reviews, comments, etc.)",
            height=150
        )
        
        if st.button("🚀 Analyze Sentiment", type="primary"):
            if user_input:
                analyze_single_text(user_input)
            else:
                st.warning("⚠️ Please enter some text to analyze!")

def analyze_single_text(text):
    """Process and analyze single text"""
    cleaned_text = clean_text(text)
    polarity, subjectivity = get_sentiment(cleaned_text)
    sentiment = classify_sentiment(polarity)
    
    # Display results
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            label="😊 Sentiment",
            value=sentiment,
            delta=f"Score: {polarity:.2f}"
        )
    
    with col2:
        st.metric(
            label="🎯 Polarity",
            value=f"{polarity:.2f}",
            delta="Positive" if polarity > 0 else "Negative" if polarity < 0 else "Neutral"
        )
    
    with col3:
        st.metric(
            label="🤔 Subjectivity",
            value=f"{subjectivity:.2f}",
            delta="Subjective" if subjectivity > 0.5 else "Objective"
        )
    
    # Create gauge chart
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = polarity,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Sentiment Score"},
        delta = {'reference': 0},
        gauge = {
            'axis': {'range': [-1, 1]},
            'bar': {'color': get_sentiment_color(sentiment)},
            'steps': [
                {'range': [-1, -0.1], 'color': "#ffcccc"},
                {'range': [-0.1, 0.1], 'color': "#fff2cc"},
                {'range': [0.1, 1], 'color': "#ccffcc"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 0
            }
        }
    ))
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Store result for tab 2
    st.session_state.results_df = pd.DataFrame([{
        'Text': text[:100] + "..." if len(text) > 100 else text,
        'Sentiment': sentiment,
        'Polarity': polarity,
        'Subjectivity': subjectivity,
        'Timestamp': datetime.now()
    }])

def multiple_text_analysis():
    """Analyze multiple texts"""
    st.subheader("📊 Multiple Text Analysis")
    
    # Text input methods
    input_method = st.radio(
        "Choose input method:",
        ["Manual Entry", "Upload CSV", "Paste Multiple Lines"]
    )
    
    texts = []
    
    if input_method == "Manual Entry":
        num_texts = st.number_input("Number of texts:", min_value=2, max_value=20, value=5)
        
        for i in range(num_texts):
            text = st.text_input(f"Text {i+1}:", key=f"text_{i}")
            if text:
                texts.append(text)
    
    elif input_method == "Upload CSV":
        uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            text_column = st.selectbox("Select text column:", df.columns)
            texts = df[text_column].dropna().tolist()
    
    else:  # Paste Multiple Lines
        multi_text = st.text_area(
            "Paste multiple texts (one per line):",
            height=200,
            placeholder="Line 1: First text here\nLine 2: Second text here\n..."
        )
        if multi_text:
            texts = [line.strip() for line in multi_text.split('\n') if line.strip()]
    
    if texts and st.button("🚀 Analyze All Texts", type="primary"):
        analyze_multiple_texts(texts)

def analyze_multiple_texts(texts):
    """Process multiple texts"""
    results = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, text in enumerate(texts):
        status_text.text(f'Analyzing text {i+1}/{len(texts)}...')
        progress_bar.progress((i + 1) / len(texts))
        
        cleaned_text = clean_text(text)
        polarity, subjectivity = get_sentiment(cleaned_text)
        sentiment = classify_sentiment(polarity)
        
        results.append({
            'Text': text[:100] + "..." if len(text) > 100 else text,
            'Sentiment': sentiment,
            'Polarity': polarity,
            'Subjectivity': subjectivity,
            'Length': len(text),
            'Word_Count': len(text.split()),
            'Timestamp': datetime.now()
        })
    
    progress_bar.empty()
    status_text.empty()
    
    # Store results
    st.session_state.results_df = pd.DataFrame(results)
    
    # Quick summary
    df = st.session_state.results_df
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        positive_count = len(df[df['Sentiment'].str.contains('Positive')])
        st.metric("😊 Positive", positive_count)
    
    with col2:
        negative_count = len(df[df['Sentiment'].str.contains('Negative')])
        st.metric("😢 Negative", negative_count)
    
    with col3:
        neutral_count = len(df[df['Sentiment'].str.contains('Neutral')])
        st.metric("😐 Neutral", neutral_count)
    
    with col4:
        avg_polarity = df['Polarity'].mean()
        st.metric("📊 Avg Polarity", f"{avg_polarity:.2f}")

def sample_data_analysis():
    """Analyze sample data"""
    st.subheader("💡 Sample Data Analysis")
    
    # Sample texts
    sample_texts = [
        "I absolutely love this product! It's amazing and works perfectly.",
        "This is the worst experience I've ever had. Totally disappointed.",
        "The weather is okay today, nothing special.",
        "Fantastic service! Highly recommend to everyone.",
        "Not sure about this. It's neither good nor bad.",
        "Terrible quality and poor customer support. Avoid at all costs!",
        "Great job on the presentation! Very well done.",
        "The movie was boring and too long. Waste of time.",
        "Perfect solution for my needs. Exactly what I was looking for!",
        "Average performance. Could be better but not the worst."
    ]
    
    st.info("🎯 Click the button below to analyze pre-loaded sample texts")
    
    if st.button("🚀 Analyze Sample Data", type="primary"):
        analyze_multiple_texts(sample_texts)

def display_results():
    """Display comprehensive results"""
    df = st.session_state.results_df
    
    st.subheader("📊 Analysis Results")
    
    # Sentiment distribution chart
    sentiment_counts = df['Sentiment'].value_counts()
    
    fig = px.pie(
        values=sentiment_counts.values,
        names=sentiment_counts.index,
        title="Sentiment Distribution",
        color_discrete_map={
            'Positive 😊': '#2ecc71',
            'Negative 😢': '#e74c3c',
            'Neutral 😐': '#f39c12'
        }
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Polarity vs Subjectivity scatter plot
        fig2 = px.scatter(
            df, x='Polarity', y='Subjectivity',
            color='Sentiment',
            title="Polarity vs Subjectivity",
            hover_data=['Text']
        )
        st.plotly_chart(fig2, use_container_width=True)
    
    # Word cloud
    if st.checkbox("Show Word Cloud", True):
        all_text = ' '.join(df['Text'].astype(str))
        
        if all_text.strip():
            wordcloud = WordCloud(
                width=800, height=400,
                background_color='white',
                colormap='viridis'
            ).generate(all_text)
            
            fig3, ax = plt.subplots(figsize=(10, 5))
            ax.imshow(wordcloud, interpolation='bilinear')
            ax.axis('off')
            st.pyplot(fig3)
    
    # Data table
    st.subheader("📋 Detailed Results")
    st.dataframe(
        df[['Text', 'Sentiment', 'Polarity', 'Subjectivity']],
        use_container_width=True
    )
    
    # Download option
    csv = df.to_csv(index=False)
    st.download_button(
        label="📥 Download Results as CSV",
        data=csv,
        file_name=f"sentiment_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime='text/csv'
    )

def show_examples():
    """Show usage examples"""
    st.subheader("💡 Usage Examples")
    
    examples = {
        "Social Media": [
            "Just had the best coffee ever! ☕️ #MondayMotivation",
            "Traffic is horrible today 😤 Running late again...",
            "Weather looks cloudy. Might rain later."
        ],
        "Product Reviews": [
            "This laptop is incredible! Fast, reliable, and great value.",
            "Poor build quality. Broke after just one week of use.",
            "It's an okay product. Does what it's supposed to do."
        ],
        "Customer Feedback": [
            "Outstanding customer service! They solved my problem quickly.",
            "Waited on hold for 2 hours. Very frustrating experience.",
            "The support was average. Got my issue resolved eventually."
        ]
    }
    
    for category, texts in examples.items():
        st.markdown(f"### {category}")
        for i, text in enumerate(texts, 1):
            polarity, _ = get_sentiment(text)
            sentiment = classify_sentiment(polarity)
            
            st.markdown(f"""
            **Example {i}:** {text}  
            *Sentiment:* {sentiment} (Score: {polarity:.2f})
            """)
        st.markdown("---")

# Initialize session state
if 'results_df' not in st.session_state:
    st.session_state.results_df = pd.DataFrame()

# Run the app
if __name__ == "__main__":
    main()
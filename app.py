# ------------------------------------------------------------
# AI Resume Screening System (Streamlit + TF-IDF + Visualization + Summary)
# Author: Suma 🌸
# ------------------------------------------------------------
# ✅ Before running this app in VS Code:
# 1️⃣ Open VS Code terminal (Ctrl + `)
# 2️⃣ Run these commands:
#       pip install streamlit PyPDF2 scikit-learn nltk matplotlib pandas
# 3️⃣ Then run:
#       streamlit run app.py
# ------------------------------------------------------------

import streamlit as st
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
import re
import pandas as pd
import matplotlib.pyplot as plt

# --- Automatically download required NLTK data ---
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

# --- CSS Styling for black background ---
st.markdown("""
    <style>
    .stApp {
        background-color: #000000;
        color: #ffffff;
        font-family: 'Segoe UI', sans-serif;
    }
    h1, h2, h3, h4 {
        color: #ffffff;
        font-weight: 700;
    }
    .stDataFrame {
        border-radius: 10px;
        color: #000000 !important;
    }
    .stButton>button {
        background-color: #1a73e8;
        color: #ffffff;
    }
    </style>
""", unsafe_allow_html=True)

# --- Helper Functions ---
def preprocess_text(text: str) -> str:
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r'http\S+', ' ', text)
    text = re.sub(r'[\r\n]+', ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = text.split()
    sw = set(stopwords.words('english'))
    tokens = [t for t in tokens if t not in sw]
    return " ".join(tokens)

def extract_text_from_pdf(file) -> str:
    try:
        reader = PyPDF2.PdfReader(file)
    except Exception:
        return ""
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)
    return "\n".join(pages)

def summarize_text(text, max_sentences=3):
    if not text or len(text.strip()) == 0:
        return "No extractable text for summary."
    sentences = re.split(r'[.\n]', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    summary = " ".join(sentences[:max_sentences])
    return summary if summary else "No extractable text for summary."

# --- Streamlit App ---
st.set_page_config(page_title="AI Resume Screening System", layout="wide")
st.markdown("## 🤖 AI-Based Resume Screening System")
st.write("Upload a Job Description and multiple Resumes to compute similarity scores using TF-IDF + Cosine Similarity and generate AI summaries.")

with st.expander("📘 Instructions"):
    st.write("""
    1️⃣ Upload your Job Description (PDF).  
    2️⃣ Upload one or more Resumes (PDF).  
    3️⃣ Click Screen Resumes.  
    ⚠ Scanned PDFs (images) may not extract text — use OCR first.
    """)

# Upload section
st.markdown("### 📂 Upload Section")
jd_file = st.file_uploader("📄 Upload Job Description (PDF)", type=["pdf"])
resume_files = st.file_uploader("👨‍💻 Upload Resumes (PDF)", type=["pdf"], accept_multiple_files=True)

# Screening process
if st.button("🚀 Screen Resumes"):
    if not jd_file:
        st.error("Please upload a Job Description PDF.")
    elif not resume_files:
        st.error("Please upload at least one resume PDF.")
    else:
        with st.spinner("🔍 Extracting text and analyzing resumes..."):
            jd_text = extract_text_from_pdf(jd_file)
            if not jd_text.strip():
                st.error("❌ Could not extract text from the Job Description. Possibly scanned?")
            else:
                pre_jd = preprocess_text(jd_text)

                resumes_data = []
                for r in resume_files:
                    text = extract_text_from_pdf(r)
                    if not text.strip():
                        st.warning(f"⚠ Could not extract text from '{r.name}' (maybe scanned).")
                    resumes_data.append((r.name, text, preprocess_text(text)))

                all_text = [pre_jd] + [t[2] for t in resumes_data]
                vectorizer = TfidfVectorizer()
                try:
                    tfidf = vectorizer.fit_transform(all_text)
                    jd_vec = tfidf[0]
                    resume_vecs = tfidf[1:]
                    scores = cosine_similarity(jd_vec, resume_vecs).flatten()
                except Exception as e:
                    st.error(f"Vectorization/Similarity Error: {e}")
                    st.stop()

                results = []
                for i, (name, raw_text, _) in enumerate(resumes_data):
                    score = scores[i]
                    summary = summarize_text(raw_text)
                    results.append({
                        "Resume": name,
                        "Match Score": round(score * 100, 2),
                        "Summary": summary
                    })

                df = pd.DataFrame(results).sort_values(by="Match Score", ascending=False)

                # Display results
                st.markdown("### 🧭 Matching Results with AI Summary")
                st.dataframe(df.reset_index(drop=True))

                st.markdown("### 🏆 Top Matching Resumes")
                top3 = df.head(3)
                for i, row in top3.iterrows():
                    st.success(f"🥇 {row['Resume']} — {row['Match Score']}% Match")
                    st.info(f"📝 Summary: {row['Summary']}")

                # --- Visual Analysis ---
                st.markdown("### 📊 Visual Analysis")
                col1, col2 = st.columns(2)

                # Pie Chart
                with col1:
                    st.markdown("#### 🥧 Match Score Distribution")
                    fig1, ax1 = plt.subplots(figsize=(5, 5))
                    colors_pie = plt.cm.tab20.colors[:len(df)]
                    ax1.pie(df["Match Score"], labels=df["Resume"], autopct="%1.1f%%",
                            startangle=90, colors=colors_pie, textprops={'color':'white'})
                    ax1.axis("equal")
                    fig1.patch.set_facecolor('#000000')
                    st.pyplot(fig1)


                # Download CSV
                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button("💾 Download Results (CSV)", csv, "results.csv", "text/csv")
                st.success("✅ Resume screening, AI summary, and visualization complete!")
# app.py
import streamlit as st
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
import re
import pandas as pd
import matplotlib.pyplot as plt

# Ensure stopwords available
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords')

# --- CSS Styling ---
st.markdown("""
    <style>
    /* App background */
    .stApp {
        background: linear-gradient(135deg, #e3f2fd, #fce4ec);
        font-family: 'Segoe UI', sans-serif;
    }
    /* Headings */
    h1, h2, h3 {
        color: #2c3e50;
        font-weight: 700;
    }
    /* Card-style boxes */
    .result-box {
        background-color: #ffffffcc;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0px 4px 8px rgba(0,0,0,0.1);
        margin-bottom: 25px;
    }
    /* Upload section */
    .upload-section {
        background-color: #f1f8e9;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #aed581;
        box-shadow: 0px 2px 4px rgba(0,0,0,0.1);
    }
    /* Dataframe */
    .stDataFrame {
        background-color: white;
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# --- Helpers ---
def preprocess_text(text: str) -> str:
    """Clean text: lowercase, remove URLs, punctuation, and stopwords."""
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
    """Extract text from PDF."""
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

# --- Streamlit UI ---
st.set_page_config(page_title="AI Resume Screening", layout="wide")
st.markdown("## 🤖 AI-Based Resume Screening System")
st.write("Upload a *Job Description* and multiple *Resumes* to analyze match scores using TF-IDF + Cosine Similarity.")

with st.expander("📘 Instructions"):
    st.write("""
    1️⃣ Upload your *Job Description (PDF)*.  
    2️⃣ Upload one or more *Resumes (PDF)*.  
    3️⃣ Click *Screen Resumes*.  
    ⚠ Note: Scanned PDFs (images) may not extract text. Use OCR first.
    """)

# Upload section
st.markdown("### 📂 Upload Section")
st.markdown('<div class="upload-section">', unsafe_allow_html=True)
jd_file = st.file_uploader("📄 Upload Job Description (PDF)", type=["pdf"])
resume_files = st.file_uploader("👨‍💻 Upload Resumes (PDF)", type=["pdf"], accept_multiple_files=True)
st.markdown('</div>', unsafe_allow_html=True)

# Main Screening Button
if st.button("🚀 Screen Resumes"):
    if not jd_file:
        st.error("Please upload a Job Description PDF.")
    elif not resume_files:
        st.error("Please upload at least one resume PDF.")
    else:
        with st.spinner("Extracting text and analyzing resumes..."):
            jd_text = extract_text_from_pdf(jd_file)
            if not jd_text.strip():
                st.error("Could not extract text from the Job Description. Is it scanned?")
            else:
                pre_jd = preprocess_text(jd_text)
                resumes_data = []
                for r in resume_files:
                    text = extract_text_from_pdf(r)
                    if not text.strip():
                        st.warning(f"⚠ Could not extract text from '{r.name}' (maybe scanned).")
                    resumes_data.append((r.name, preprocess_text(text)))

                all_text = [pre_jd] + [t for (_, t) in resumes_data]
                vectorizer = TfidfVectorizer()
                try:
                    tfidf = vectorizer.fit_transform(all_text)
                    jd_vec = tfidf[0]
                    resume_vecs = tfidf[1:]
                    scores = cosine_similarity(jd_vec, resume_vecs).flatten()
                except Exception as e:
                    st.error(f"Vectorization/Similarity Error: {e}")
                    st.stop()

                results = [{"Resume": name, "Match Score": round(score * 100, 2)} 
                           for i, (name, _) in enumerate(resumes_data)]
                df = pd.DataFrame(results).sort_values(by="Match Score", ascending=False)

                # --- Results Section ---
                st.markdown("### 🧭 Matching Results")
                st.markdown('<div class="result-box">', unsafe_allow_html=True)
                st.dataframe(df.reset_index(drop=True))
                st.markdown('</div>', unsafe_allow_html=True)

                # --- Visualization Section ---
                st.markdown("### 📊 Visual Analysis")

                col1, col2 = st.columns(2)

                # Pie Chart
                with col1:
                    st.markdown("#### 🥧 Match Score Distribution")
                    fig1, ax1 = plt.subplots(figsize=(5, 5))
                    ax1.pie(df["Match Score"], labels=df["Resume"], autopct="%1.1f%%", startangle=90)
                    ax1.axis("equal")
                    st.pyplot(fig1)

                # Bar Chart
                with col2:
                    st.markdown("#### 📈 Resume Comparison (Bar Chart)")
                    fig2, ax2 = plt.subplots(figsize=(6, 5))
                    ax2.barh(df["Resume"], df["Match Score"], color="#42a5f5")
                    ax2.set_xlabel("Match Score (%)")
                    ax2.set_ylabel("Resume Name")
                    ax2.invert_yaxis()
                    st.pyplot(fig2)

                # --- Download Button ---
                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button("💾 Download Results (CSV)", csv, "results.csv", "text/csv")
                st.success("✅ Resume screening and analysis complete!")
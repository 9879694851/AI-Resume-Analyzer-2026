
import streamlit as st
import PyPDF2
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import sqlite3
from datetime import datetime

# Connect to Database
conn = sqlite3.connect("resume_database.db")

cursor = conn.cursor()

# Create Table
cursor.execute("""
CREATE TABLE IF NOT EXISTS resume_analysis (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_name TEXT,
    job_description TEXT,
    match_score REAL,
    matching_skills TEXT,
    missing_skills TEXT,
    analysis_date TEXT
)
""")

conn.commit()
conn.close()


# Function to Save Analysis
def save_to_database(name, job, score, matching, missing):

    conn = sqlite3.connect("resume_database.db")
    cursor = conn.cursor()

    cursor.execute("""
    INSERT INTO resume_analysis
    (candidate_name, job_description, match_score,
     matching_skills, missing_skills, analysis_date)
    VALUES (?, ?, ?, ?, ?, ?)
    """, (
        name,
        job,
        score,
        ", ".join(matching),
        ", ".join(missing),
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄"
)

st.title("🤖 AI Resume Analyzer")
st.write("Analyze your resume against a job description.")

def extract_resume_text(pdf_file):
    reader = PyPDF2.PdfReader(pdf_file)
    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    return text


def calculate_similarity(resume, job):
    documents = [resume, job]

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(documents)

    score = cosine_similarity(
        matrix[0:1],
        matrix[1:2]
    )

    return round(score[0][0] * 100, 2)


def find_skills(text):
    skills = [
        "python", "java", "machine learning",
        "deep learning", "artificial intelligence",
        "data science", "sql", "html", "css",
        "javascript", "pandas", "numpy",
        "tensorflow", "pytorch", "communication"
    ]

    text = text.lower()

    return [
        skill for skill in skills
        if re.search(r"\b" + re.escape(skill) + r"\b", text)
    ]


st.header("Upload Resume")

uploaded_file = st.file_uploader(
    "Choose your resume PDF",
    type=["pdf"]
)

st.header("Job Description")

job_description = st.text_area(
    "Paste the job description here",
    height=180
)

if st.button("Analyze Resume"):

    if uploaded_file is None:
        st.error("Please upload your resume.")

    elif not job_description.strip():
        st.error("Please enter a job description.")

    else:
        try:
            resume_text = extract_resume_text(uploaded_file)

            if not resume_text.strip():
                st.error("No readable text found in PDF.")

            else:
                score = calculate_similarity(
                    resume_text,
                    job_description
                )

                resume_skills = find_skills(resume_text)
                job_skills = find_skills(job_description)

                matching = [
                    skill for skill in job_skills
                    if skill in resume_skills
                ]

                missing = [
                    skill for skill in job_skills
                    if skill not in resume_skills
                ]

                st.divider()
                st.header("Analysis Results")

                st.metric("Resume Match Score", f"{score}%")

                st.subheader("✅ Matching Skills")
                st.write(", ".join(matching) if matching else "None found")

                st.subheader("❌ Missing Skills")
                st.write(", ".join(missing) if missing else "None found")

                st.subheader("💡 Suggestions")

                if missing:
                    st.write(
                        "Consider improving these skills: "
                        + ", ".join(missing)
                    )
                else:
                    st.write("Your resume includes the identified skills.")

                st.success("Analysis completed!")

        except Exception as e:
            st.error(f"Error: {e}")

st.divider()
st.caption("AI Resume Analyzer | Python + NLP + Machine Learning")
import os
import re
import nltk
import pandas as pd
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- NLTK SETUP ----------------
nltk.download('stopwords')
from nltk.corpus import stopwords
STOPWORDS = stopwords.words('english')

# ---------------- CONFIG ----------------
RESUME_FOLDER = "resumes"
OUTPUT_FILE = "ats_results_final.csv"

# ---------------- CLEAN TEXT ----------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9@.+ ]', ' ', text)
    words = [w for w in text.split() if w not in STOPWORDS]
    return " ".join(words)

# ---------------- PDF TEXT EXTRACTION ----------------
def extract_pdf(path):
    reader = PyPDF2.PdfReader(path)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text

# ---------------- NAME EXTRACTION ----------------
def extract_name(text):
    lines = text.split("\n")[:10]  # top lines only
    for line in lines:
        line = line.strip()
        if (
            2 <= len(line.split()) <= 4 and
            not any(word in line.lower() for word in [
                "resume", "engineer", "developer", "email", "phone",
                "linkedin", "github", "@", "http"
            ])
        ):
            return line
    return "Not Found"

# ---------------- EMAIL EXTRACTION ----------------
def extract_email(text):
    pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    matches = re.findall(pattern, text)
    return matches[0] if matches else "Not Found"

# ---------------- PHONE EXTRACTION ----------------
def extract_phone(text):
    pattern = r'(\+91[\s-]?\d{10}|\b\d{10}\b)'
    matches = re.findall(pattern, text)
    return matches[0] if matches else "Not Found"

# ---------------- SIMILARITY SCORE ----------------
def similarity_score(resume, jd):
    tfidf = TfidfVectorizer()
    vectors = tfidf.fit_transform([resume, jd])
    return cosine_similarity(vectors[0:1], vectors[1:2])[0][0]

# ---------------- KEYWORD SCORE ----------------
def keyword_score(resume, jd):
    resume_words = set(resume.split())
    jd_words = set(jd.split())
    if not jd_words:
        return 0
    return len(resume_words.intersection(jd_words)) / len(jd_words)

# ---------------- EXPERIENCE SCORE ----------------
EXPERIENCE_TERMS = [
    "project", "experience", "internship",
    "developed", "implemented", "built",
    "deployed", "designed"
]

def experience_score(resume):
    count = sum(1 for word in EXPERIENCE_TERMS if word in resume)
    return min(count / len(EXPERIENCE_TERMS), 1)

# ---------------- LOAD JOB DESCRIPTION ----------------
with open("job_description.txt", encoding="utf-8") as f:
    jd_clean = clean_text(f.read())

results = []

# ---------------- PROCESS RESUMES ----------------
for file in os.listdir(RESUME_FOLDER):
    if file.endswith(".pdf"):
        raw_text = extract_pdf(os.path.join(RESUME_FOLDER, file))

        name = extract_name(raw_text)
        email = extract_email(raw_text)
        phone = extract_phone(raw_text)

        resume_clean = clean_text(raw_text)

        sim = similarity_score(resume_clean, jd_clean)
        kw = keyword_score(resume_clean, jd_clean)
        exp = experience_score(resume_clean)

        # -------- FINAL ATS SCORE (WEIGHTED) --------
        final_score = round(
            (sim * 50) + (kw * 30) + (exp * 20),
            2
        )

        decision = "SELECTED" if final_score >= 50 else "REJECTED"

        results.append({
            "Candidate_Name": name,
            "Email": email,
            "Phone_Number": phone,
            "Final_ATS_Score": final_score,
            "Decision": decision
        })

# ---------------- SAVE CSV ----------------
df = pd.DataFrame(results)
df.to_csv(OUTPUT_FILE, index=False)

print("✅ ATS Resume Screening Completed Successfully")
print(df)

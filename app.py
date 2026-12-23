import io
import os
import re
import subprocess
import tempfile
import docx2txt
import joblib
import nltk
from nltk.corpus import stopwords
import pandas as pd
from pypdf import PdfReader
import streamlit as st

# --- Page Setup ---
st.set_page_config(
    page_title='Resume Classifier Pro',
    page_icon='📄',
    layout='wide',
)

# --- Custom Styling ---
st.markdown(
    """
    <style>
      .main-header {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 1.8rem 2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.5rem;
      }
      .main-header h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
      }
      .main-header p {
        margin: 0.4rem 0 0 0;
        opacity: 0.9;
        font-size: 1rem;
      }
      .result-card {
        background-color: #f8f9fc;
        border: 1px solid #e3e8f0;
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 1rem;
      }
      .badge {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 0.4rem;
        background-color: #e8f0fe;
        color: #1a56db;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- Cached Resources ---
@st.cache_resource
def load_stopwords():
  nltk.download('stopwords', quiet=True)
  return set(stopwords.words('english'))


@st.cache_resource
def load_model():
  return joblib.load('resume_classifier_pipeline.pkl')


stop_words = load_stopwords()
model = load_model()


# --- Text Extraction ---
def extract_text(uploaded_file):
  ext = os.path.splitext(uploaded_file.name)[1].lower()
  file_bytes = uploaded_file.getvalue()

  if ext == '.docx':
    return docx2txt.process(io.BytesIO(file_bytes))
  elif ext == '.pdf':
    reader = PdfReader(io.BytesIO(file_bytes))
    return '\n'.join(page.extract_text() or '' for page in reader.pages)
  elif ext == '.doc':
    with tempfile.NamedTemporaryFile(delete=False, suffix='.doc') as tmp:
      tmp.write(file_bytes)
      tmp_path = tmp.name
    try:
      subprocess.run(
          [
              'libreoffice',
              '--headless',
              '--convert-to',
              'txt:Text',
              tmp_path,
              '--outdir',
              '/tmp',
          ],
          check=True,
          stdout=subprocess.DEVNULL,
          stderr=subprocess.DEVNULL,
      )
      txt_path = os.path.join(
          '/tmp', os.path.splitext(os.path.basename(tmp_path))[0] + '.txt'
      )
      with open(txt_path, 'r', encoding='utf-8', errors='ignore') as f:
        text = f.read()
      os.remove(txt_path)
      return text
    finally:
      os.remove(tmp_path)
  return ''


# --- Experience Extraction ---
def extract_experience(raw_text):
  text = re.sub(r'\s+', ' ', raw_text.lower())

  # 1. Check for explicit fresher / entry-level keywords
  is_fresher = bool(
      re.search(
          r'\b(fresher|entry[\s-]?level|recent graduate|fresh graduate|0\s*(?:years?|yrs?))\b',
          text,
      )
  )

  # 2. Match patterns like "3.5 years", "4+ yrs of experience", "experience: 2 years"
  exp_patterns = [
      r'(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)(?:\s+of)?(?:\s+[\w-]+){0,3}\s+experience',
      r'experience(?:\s+of|\s*:|\s*-|\s+is)?\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)',
      r'over\s+(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)',
      r'around\s+(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)',
  ]

  found_years = []
  for pattern in exp_patterns:
    for match in re.findall(pattern, text):
      try:
        val = float(match)
        if 0 < val <= 40:  # ignore unrealistic numbers like years (2024)
          found_years.append(val)
      except ValueError:
        pass

  # Format final output
  if found_years:
    max_yrs = max(found_years)
    formatted_yrs = f'{int(max_yrs) if max_yrs.is_integer() else max_yrs} Years'
    if is_fresher:
      return f'Fresher ({formatted_yrs} mentioned)'
    return formatted_yrs

  if is_fresher:
    return 'Fresher'

  return 'Not Mentioned'


# --- Text Cleaning (matches training pipeline) ---
def clean_resume_text(text):
  text = text.lower()
  text = re.sub(r'http\S+|www\S+|\S+@\S+', ' ', text)
  text = re.sub(r'[^a-z\s]', ' ', text)
  words = [w for w in text.split() if w not in stop_words and len(w) > 1]
  return ' '.join(words)


# --- Sidebar ---
with st.sidebar:
  st.header('About')
  st.write(
      'This app classifies uploaded resumes into four roles using a **TF-IDF + Logistic Regression** pipeline:'
  )
  st.markdown(
      """
      <span class="badge">Peoplesoft</span>
      <span class="badge">React Developer</span>
      <span class="badge">SQL Developer</span>
      <span class="badge">Workday</span>
      """,
      unsafe_allow_html=True,
  )
  st.divider()
  st.caption('Supported formats: `.pdf`, `.docx`, `.doc`')
  st.caption('Also extracts years of experience or **Fresher** status.')


# --- Header ---
st.markdown(
    """
    <div class="main-header">
      <h1>📄 Resume Category Classifier</h1>
      <p>Upload one or more resumes to instantly predict the job role, confidence score, and experience level.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- File Uploader ---
uploaded_files = st.file_uploader(
    'Upload Resume(s)',
    type=['pdf', 'docx', 'doc'],
    accept_multiple_files=True,
    help='You can drag and drop multiple resumes at once.',
)

if uploaded_files:
  summary_rows = []

  for file in uploaded_files:
    try:
      raw_text = extract_text(file)
      cleaned = clean_resume_text(raw_text)

      if not cleaned:
        st.warning(f'Could not extract readable text from **{file.name}**.')
        continue

      # Predict category & probabilities
      prediction = model.predict([cleaned])[0]
      probs = model.predict_proba([cleaned])[0]
      confidence = max(probs) * 100

      # Extract experience
      experience = extract_experience(raw_text)

      summary_rows.append({
          'File Name': file.name,
          'Predicted Role': prediction,
          'Confidence': f'{confidence:.1f}%',
          'Experience': experience,
          'Word Count': len(cleaned.split()),
      })

      # --- Individual Resume Card ---
      with st.expander(f'📑 {file.name}  —  **{prediction}** | {experience}', expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric('Predicted Role', prediction)
        c2.metric('Confidence', f'{confidence:.1f}%')
        c3.metric('Experience', experience)
        c4.metric('Cleaned Words', len(cleaned.split()))

        left_col, right_col = st.columns([1.2, 1])

        with left_col:
          st.markdown('**Role Probability Breakdown**')
          prob_df = pd.DataFrame({
              'Category': model.classes_,
              'Confidence (%)': [round(p * 100, 2) for p in probs],
          }).sort_values(by='Confidence (%)', ascending=False)
          st.bar_chart(prob_df.set_index('Category'), height=220)

        with right_col:
          st.markdown('**Detailed Scores**')
          st.dataframe(
              prob_df,
              use_container_width=True,
              hide_index=True,
              column_config={
                  'Confidence (%)': st.column_config.ProgressColumn(
                      'Confidence (%)',
                      format='%.1f%%',
                      min_value=0,
                      max_value=100,
                  )
              },
          )

    except Exception as e:
      st.error(f'Error processing **{file.name}**: {e}')

  # --- Batch Summary Table ---
  if len(summary_rows) > 1:
    st.divider()
    st.subheader('📊 Summary of All Uploaded Resumes')
    summary_df = pd.DataFrame(summary_rows)
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    csv_data = summary_df.to_csv(index=False).encode('utf-8-sig')
    st.download_button(
        label='⬇️ Download Results as CSV',
        data=csv_data,
        file_name='resume_classification_results.csv',
        mime='text/csv',
    )
else:
  st.info('👆 Upload a `.pdf`, `.docx`, or `.doc` resume above to get started.')
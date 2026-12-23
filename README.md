# Resume Category Classifier

A Streamlit web app that classifies uploaded resumes (`.pdf`, `.docx`, `.doc`) into four job roles (**Peoplesoft**, **React Developer**, **SQL Developer**, **Workday**) using a TF-IDF + Logistic Regression pipeline, and extracts mentioned years of experience or Fresher status.

## Files

- `app.py` — Streamlit application
- `resume_classifier_pipeline.pkl` — Trained scikit-learn pipeline
- `requirements.txt` — Python dependencies
- `packages.txt` — System dependency (`libreoffice`, used for `.doc` conversion on Linux / Streamlit Community Cloud)

## Run Locally

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Notes

- `.doc` file conversion requires `libreoffice` installed and available on your `PATH`.
- `resume_classifier_pipeline.pkl` is included in this repository so the app runs out of the box.

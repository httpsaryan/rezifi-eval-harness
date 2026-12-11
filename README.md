# 🧪 Resume-Tailor Eval Harness

A lightweight evaluation harness built to audit AI-tailored resumes against a candidate's original resume and target JD—ensuring rewrites stay strong **without inventing facts**.

Built in Python + Streamlit + Gemini 2.5 Flash (Structured Outputs via Pydantic) as a proof-of-work for the **Fresher Gen AI Engineer** role at Rezifi.

## What It Checks
1. **Deterministic Layer (Python):** Regex-based numeric/metric diff (catches newly invented numbers) and word-count delta.
2. **LLM-as-a-Judge Layer (Structured JSON):**
   - **Hallucination Detection:** Flags invented skills, metrics, or timeline/experience math mismatches.
   - **JD Alignment:** Separates genuine evidence from keyword stuffing.
   - **Strict Schema:** Enforces Pydantic JSON output for repeatable, automated test runs.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

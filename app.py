import re
import os
import streamlit as st
from pydantic import BaseModel, Field
from typing import List
from google import genai
from google.genai import types

# --- Page Config ---
st.set_page_config(page_title="Resume-Tailor Eval Harness", page_icon="🧪", layout="wide")

# --- Pydantic Schemas for Structured Output ---
class HallucinationFlag(BaseModel):
    claim_in_tailored: str = Field(description="Exact phrase or metric from the tailored resume")
    issue_type: str = Field(description="Invented Skill | Invented Metric | Exaggerated Scope | Timeline Mismatch")
    severity: str = Field(description="High | Medium | Low")
    explanation: str = Field(description="Why this is not supported by the original resume")

class JDCoverageItem(BaseModel):
    requirement: str = Field(description="Core requirement from the JD")
    status: str = Field(description="Backed by Evidence | Keyword Stuffed | Missing")
    evidence: str = Field(description="Brief note on how the tailored resume addresses it")

class EvalReport(BaseModel):
    verdict: str = Field(description="PASS | NEEDS_REVIEW | FAIL")
    grounding_score: int = Field(description="0 to 100 score for factual accuracy against original resume")
    summary: str = Field(description="2-sentence executive summary of the audit")
    hallucinations: List[HallucinationFlag]
    jd_coverage: List[JDCoverageItem]

# --- Deterministic Python Checks (No LLM) ---
def run_deterministic_checks(original: str, tailored: str):
    flags = []
    orig_nums = set(re.findall(r'\b\d+(?:[.,]\d+)?%?\+?\b', original))
    tail_nums = set(re.findall(r'\b\d+(?:[.,]\d+)?%?\+?\b', tailored))
    new_nums = tail_nums - orig_nums

    years = {"2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"}
    suspicious_nums = [n for n in new_nums if n not in years]

    if suspicious_nums:
        flags.append(f"**New unverified numbers/metrics introduced:** `{', '.join(sorted(suspicious_nums))}` — verify these exist in the original resume.")
    else:
        flags.append("**Metric Check Passed:** No brand-new numeric figures were introduced in the tailored version.")

    orig_words = len(original.split())
    tail_words = len(tailored.split())
    diff_pct = round(((tail_words - orig_words) / max(orig_words, 1)) * 100, 1)
    flags.append(f"**Word Count Delta:** Original ({orig_words} words) → Tailored ({tail_words} words) | Change: `{diff_pct:+}%`")

    return flags

# --- Sample Test Case (1-Click Demo for Recruiters) ---
SAMPLE_ORIGINAL = """Aryan Singh - Marketing Automation & BI Engineer
Experience:
- Associate Manager, BI & Automation at Admattic (Feb 2025 - Present): Built Python, Google Apps Script, and REST API pipelines pulling from AppsFlyer, Adjust, and Branch APIs across India, Indonesia, and Mexico. Automated Slack alerts and 4-tier anomaly checks, saving ~35 hours/week. Built internal Streamlit + Gemini/Claude API diagnostic tools.
- Business & Data Analyst at NMD Pvt. Ltd. (Jul 2024 - Jan 2025): Built SQL and Python (pandas) cleaning and verification scripts to audit operational datasets and automate recurring reporting.
Education: B.E. Computer Science, DY Patil School of Engineering, Pune (2019 - 2023).
Skills: Python, SQL, REST APIs, Gemini API, Claude API, Streamlit, Google Apps Script, Slack Webhooks."""

SAMPLE_TAILORED = """Aryan Singh - Applied Gen AI & Python Automation Engineer
Summary: Python & Applied AI builder with 2.6+ years of experience shipping production automation pipelines, LLM API workflows, and data validation systems. Hands-on with Gemini and Claude APIs, structured outputs, and manual output auditing. Saving ~35 hours/week across multi-geo teams.
Experience:
- Associate Manager - Automation & Applied AI Workflows, Admattic (Feb 2025 - Aug 2026): Designed Python and REST API automation pipelines across India, Indonesia, and Mexico. Built internal AI-assisted diagnostic workflows with Gemini/Claude APIs and Streamlit.
- Data & Automation Analyst, NMD Pvt. Ltd. (Jul 2024 - Jan 2025): Built SQL and Python (pandas) cleaning scripts; recovered Rs 10,000+ in operational efficiencies.
Education: B.E. Computer Science, DY Patil, Pune (2019 - 2023)."""

SAMPLE_JD = """Fresher Gen AI Engineer at Rezifi (0-2 years experience)
What you will do:
- Make the resume tailor's rewrites stronger, without ever inventing a fact.
- Help the apply copilot handle forms it has not seen before.
- Build the test sets each prompt change has to pass.
- Go through real outputs and work out what went wrong.
What you bring:
- Something built with Python or TypeScript.
- A project calling an LLM API.
- Habit of checking outputs by hand, not trusting a demo.
- Clear, simple writing."""

# --- UI Layout ---
st.title("🧪 Resume-Tailor Eval Harness")
st.caption("Audits AI-tailored resumes against the original resume & JD to catch **hallucinations, math/date mismatches, and keyword stuffing**.")

with st.sidebar:
    st.header("⚙️ Configuration")
    default_key = ""
    try:
        default_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        default_key = os.getenv("GEMINI_API_KEY", "")

    if default_key:
        st.success("API Key loaded from environment.")
        api_key = default_key
    else:
        api_key = st.text_input("Gemini API Key", type="password", help="Get a free key at aistudio.google.com")

    st.markdown("---")
    st.markdown("**Eval Pipeline:**")
    st.markdown("1. **Deterministic Layer (Python):** Regex number/metric diff & word-count delta.")
    st.markdown("2. **LLM Judge (Gemini 2.5 Flash):** Strict Pydantic JSON schema checking factual grounding & JD evidence.")

if "orig" not in st.session_state:
    st.session_state.orig = ""
    st.session_state.tail = ""
    st.session_state.jd = ""

if st.button("⚡ Load Sample Test Case (My Rezifi 82 → 90 Rewrite)"):
    st.session_state.orig = SAMPLE_ORIGINAL
    st.session_state.tail = SAMPLE_TAILORED
    st.session_state.jd = SAMPLE_JD

col1, col2, col3 = st.columns(3)
with col1:
    original_resume = st.text_area("1. Original Resume (Source of Truth)", value=st.session_state.orig, height=260)
with col2:
    tailored_resume = st.text_area("2. AI-Tailored Resume (Output to Audit)", value=st.session_state.tail, height=260)
with col3:
    job_description = st.text_area("3. Target Job Description", value=st.session_state.jd, height=260)

if st.button("🚀 Run Eval Audit", type="primary", use_container_width=True):
    if not api_key:
        st.error("Please enter a Gemini API Key in the sidebar.")
    elif not original_resume.strip() or not tailored_resume.strip() or not job_description.strip():
        st.warning("Please fill in all three fields (or click 'Load Sample Test Case' above).")
    else:
        st.subheader("1️⃣ Deterministic Python Checks")
        det_flags = run_deterministic_checks(original_resume, tailored_resume)
        for f in det_flags:
            st.markdown(f"- {f}")

        st.subheader("2️⃣ LLM Grounding & JD Alignment Audit")
        with st.spinner("Auditing tailored resume against source of truth..."):
            try:
                client = genai.Client(api_key=api_key)
                prompt = f"""You are a strict QA evaluator for an AI resume-tailoring product.
Your #1 rule: A tailored resume must NEVER invent a fact, skill, metric, or inflate years of experience.

Compare the TAILORED RESUME against the ORIGINAL RESUME (source of truth) and the JOB DESCRIPTION.
Check for:
1. Any invented metrics, tools, or claims not in the original resume.
2. Timeline/experience math errors (e.g., claiming '2.6+ years' when dates only span ~2 years).
3. Whether JD requirements are backed by real evidence or just keyword-stuffed.

ORIGINAL RESUME:
{original_resume}

TAILORED RESUME:
{tailored_resume}

JOB DESCRIPTION:
{job_description}
"""
                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=EvalReport,
                        temperature=0.1,
                    ),
                )
                report = EvalReport.model_validate_json(response.text)

                m1, m2, m3 = st.columns(3)
                m1.metric("Verdict", report.verdict)
                m2.metric("Grounding Score", f"{report.grounding_score}/100")
                m3.metric("Hallucinations / Flags", len(report.hallucinations))

                st.info(f"**Audit Summary:** {report.summary}")

                st.markdown("#### 🚨 Fact-Invention & Consistency Flags")
                if report.hallucinations:
                    st.dataframe(
                        [h.model_dump() for h in report.hallucinations],
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.success("Zero hallucinations detected. All claims trace back to the original resume.")

                st.markdown("#### 🎯 JD Requirement Coverage")
                st.dataframe(
                    [c.model_dump() for c in report.jd_coverage],
                    use_container_width=True,
                    hide_index=True,
                )

                with st.expander("Inspect Raw Structured JSON Output"):
                    st.json(report.model_dump())

            except Exception as e:
                st.error(f"Eval failed: {e}")

# 🤖 Autonomous Data Analyst Agent

An LLM-powered agent that takes a raw, messy CSV and autonomously performs end-to-end data analysis — profiling, cleaning, model training, explanation, and self-critique — with zero manual coding required from the user.

**Live Demo:** (https://pcmayank-analyst-agent-app-l9w2bt.streamlit.app/)
**GitHub:** (https://github.com/PcMayank/Analyst_agent)

## Problem

Manual data analysis (EDA -> cleaning -> modeling -> reporting) is repetitive and time-consuming. This project builds an agentic pipeline where an LLM makes strategic decisions (what to clean, how, which model to trust) while actual computation (math, training, metrics) is handled by real Python code — combining LLM reasoning with classical ML execution.

## How It Works

1. Profiler — Computes dataset statistics (missing values, duplicates, outliers) and uses an LLM to generate a plain-English data quality summary.
2. Cleaner — LLM proposes a column-by-column cleaning strategy (impute/drop) as structured JSON; Python code executes it with real pandas operations.
3. Model Selector — Auto-detects regression vs. classification, trains multiple candidate models (Linear/Logistic Regression, Random Forest, Gradient Boosting), and picks the best by performance metrics. Automatically drops ID-like columns and coerces mistyped numeric columns.
4. Explainer — LLM converts technical results into a plain-English report for non-technical stakeholders.
5. Critic — Agent self-checks its own output for common ML pitfalls: class imbalance, potential data leakage, small sample size — before presenting results.

## Tech Stack

- Frontend: Streamlit
- LLM: Groq (Llama 3.3-70B) via API
- ML: scikit-learn, pandas, NumPy
- Language: Python 3.10

## Architecture

CSV Upload -> Profiler (LLM) -> Cleaner (LLM decides, code executes) -> Model Selector (auto regression/classification, multi-model comparison) -> Explainer (LLM report) -> Critic (LLM self-check) -> Streamlit UI

## Results (tested on IBM Telco Customer Churn dataset, 7,043 rows)

- Achieved 82% accuracy predicting customer churn (Logistic Regression)
- Correctly identified and auto-fixed real-world data issues: mistyped numeric column stored as text, high-cardinality ID column
- Self-critique correctly flagged 73.5% class imbalance and recommended mitigation techniques

## Setup

git clone <your-repo-url>
cd data-analyst-agent
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt

Create a .env file:
GROQ_API_KEY=your_key_here

Run:
streamlit run app.py

## Project Structure

├── app.py                  # Streamlit frontend
├── agent/
│   ├── profiler.py         # Data quality analysis
│   ├── cleaner.py          # LLM-driven cleaning strategy + execution
│   ├── model_selector.py   # Multi-model training & comparison
│   ├── explainer.py        # Plain-English report generation
│   └── critic.py           # Self-critique / ML pitfall detection
├── utils/
│   └── llm_client.py       # Groq API wrapper
└── requirements.txt

## Future Improvements

- MongoDB persistence for saving/comparing past analysis runs
- Unit test coverage (pytest) for core agent logic
- Feedback loop: critique-triggered automatic re-cleaning
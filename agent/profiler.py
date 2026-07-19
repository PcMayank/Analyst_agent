import pandas as pd
from utils.llm_client import ask_llm

def profile_data(df: pd.DataFrame) -> dict:
    """
    Returns structured profiling info + LLM's natural-language summary.
    """
    profile = {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "missing_pct": (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
        "numeric_summary": df.describe().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
    }

    summary_text = f"""
    Dataset shape: {profile['shape']}
    Columns and types: {profile['dtypes']}
    Missing values (%): {profile['missing_pct']}
    Duplicate rows: {profile['duplicate_rows']}
    Numeric summary stats: {profile['numeric_summary']}
    """

    system_prompt = """You are a data quality analyst. Given dataset statistics, 
    write a concise 4-6 sentence summary of the data quality issues you observe: 
    missing data problems, potential outliers, type mismatches, or anything 
    that would concern a data scientist before modeling. Be specific, not generic."""

    llm_summary = ask_llm(system_prompt, summary_text)
    profile["llm_summary"] = llm_summary

    return profile
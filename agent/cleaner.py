import pandas as pd
import json
from utils.llm_client import ask_llm

def get_cleaning_plan(profile: dict) -> dict:
    """
    Asks LLM to decide cleaning strategy per column based on profile.
    Returns a structured JSON plan so code can execute it reliably.
    """
    system_prompt = """You are a data cleaning strategist. Based on the dataset profile given, 
    decide a cleaning action for each column that has missing values or issues.
    Respond ONLY in valid JSON, no markdown, no explanation, in this exact format:
    {
      "column_name": {"action": "impute_mean" | "impute_median" | "impute_mode" | "drop_column" | "drop_rows", "reason": "short reason"}
    }
    Only include columns that need action. If no columns need action, return {}.
    """

    user_prompt = f"""
    Missing value percentages: {profile['missing_pct']}
    Column types: {profile['dtypes']}
    """

    raw_response = ask_llm(system_prompt, user_prompt)

    # Strip potential markdown fencing the LLM might add despite instructions
    cleaned = raw_response.strip().replace("```json", "").replace("```", "")

    try:
        plan = json.loads(cleaned)
    except json.JSONDecodeError:
        print("Warning: LLM did not return valid JSON. Raw response:", raw_response)
        plan = {}

    return plan


def execute_cleaning_plan(df: pd.DataFrame, plan: dict) -> pd.DataFrame:
    """
    Executes the LLM's cleaning plan using actual pandas operations.
    LLM decides the strategy; code does the actual math.
    """
    df = df.copy()

    for col, instruction in plan.items():
        if col not in df.columns:
            continue

        action = instruction.get("action")

        if action == "impute_mean" and pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].mean())
        elif action == "impute_median" and pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        elif action == "impute_mode":
            df[col] = df[col].fillna(df[col].mode()[0])
        elif action == "drop_column":
            df = df.drop(columns=[col])
        elif action == "drop_rows":
            df = df.dropna(subset=[col])

    # Also drop exact duplicate rows regardless of LLM plan — standard practice
    df = df.drop_duplicates()

    return df
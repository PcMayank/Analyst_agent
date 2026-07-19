import pandas as pd
from utils.llm_client import ask_llm


def self_critique(df: pd.DataFrame, target_col: str, model_results: dict) -> str:
    """
    Agent reviews its own pipeline for common ML mistakes before finalizing.
    This is the 'self-check' step that differentiates it from a plain pipeline.
    """
    checks = {}

    # Check 1: Class imbalance (classification only)
    if model_results.get("task_type") == "classification":
        class_counts = df[target_col].value_counts(normalize=True).to_dict()
        max_class_pct = max(class_counts.values())
        checks["class_imbalance"] = f"Largest class represents {max_class_pct:.1%} of data"
    else:
        checks["class_imbalance"] = "N/A - regression task"

    # Check 2: Potential data leakage - suspiciously high performance
    results = model_results.get("results", {})
    best_model = model_results.get("best_model_name")
    if model_results.get("task_type") == "classification":
        best_score = results.get(best_model, {}).get("accuracy", 0)
        checks["leakage_flag"] = "Accuracy above 98% - verify no target leakage" if best_score > 0.98 else "No obvious leakage signal"
    else:
        best_score = results.get(best_model, {}).get("r2_score", 0)
        checks["leakage_flag"] = "R2 above 0.98 - verify no target leakage" if best_score > 0.98 else "No obvious leakage signal"

    # Check 3: Small dataset warning
    checks["sample_size_flag"] = "Small dataset (<100 rows) - results may not generalize" if len(df) < 100 else "Sample size adequate"

    system_prompt = """You are a critical ML reviewer. Given these automated checks on a trained model, 
    write a short 3-4 sentence critique flagging any real concerns a data scientist should double-check 
    before trusting this model in production. Be direct and specific, skip anything not flagged as an issue."""

    user_prompt = f"Checks performed: {checks}"

    critique = ask_llm(system_prompt, user_prompt)
    return critique
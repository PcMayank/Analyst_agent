from utils.llm_client import ask_llm


def generate_report(profile: dict, cleaning_plan: dict, model_results: dict) -> str:
    """
    Takes all pipeline outputs and writes a plain-English report for a non-technical reader.
    """
    system_prompt = """You are a data science communicator. Write a clear, plain-English report 
    summarizing an automated data analysis pipeline's findings for a business stakeholder who is 
    not technical. Cover: (1) data quality issues found and how they were handled, (2) which model 
    performed best and its performance in simple terms, (3) the top factors driving predictions, 
    (4) one or two caveats worth knowing. Keep it under 250 words, no jargon without explanation."""

    user_prompt = f"""
    Data profiling summary: {profile.get('llm_summary', 'N/A')}
    Cleaning actions taken: {cleaning_plan}
    Task type: {model_results.get('task_type')}
    Model comparison results: {model_results.get('results')}
    Best model: {model_results.get('best_model_name')}
    Top feature importances: {model_results.get('feature_importance')}
    """

    report = ask_llm(system_prompt, user_prompt)
    return report
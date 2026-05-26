"""Toy evaluation samples for testing the pipeline."""

from evolve_compressor_mb.data_types import EvalSample

TOY_SAMPLES = [
    EvalSample(
        sample_id="qa_001",
        task="qa",
        text=(
            "Alice met Bob in London on Tuesday. They discussed the merger plan. "
            "The budget was 5 million dollars. Bob preferred option A because it reduced risk."
        ),
        question="Which option did Bob prefer?",
        options=["Option A", "Option B", "Option C", "Option D"],
        answer="A",
        key_events=["Alice", "Bob", "London", "Tuesday", "5 million", "option A", "risk"],
    ),
    EvalSample(
        sample_id="qa_002",
        task="qa",
        text=(
            "The report states that revenue grew by 12 percent in Q2. "
            "Operating costs fell by 3 percent. Net profit margin improved to 8 percent. "
            "The CEO attributed the success to new market expansion in Southeast Asia."
        ),
        question="What happened to operating costs?",
        options=["Increased by 3%", "Fell by 3%", "Stayed the same", "Fell by 12%"],
        answer="B",
        key_events=["revenue", "12 percent", "Q2", "3 percent", "8 percent", "CEO", "Southeast Asia"],
    ),
    EvalSample(
        sample_id="summary_001",
        task="summary",
        text=(
            "Mia: Are we still meeting at 5?\n"
            "Jake: Yes, at the Italian place near the office.\n"
            "Mia: Great, should I bring the project notes?\n"
            "Jake: Please do, we need to finalize the budget section."
        ),
        question="Summarize the dialogue.",
        answer=(
            "Mia and Jake confirmed their 5 o'clock meeting at an Italian restaurant. "
            "Jake asked Mia to bring project notes to finalize the budget."
        ),
        key_events=["5", "Italian", "project notes", "budget"],
    ),
]

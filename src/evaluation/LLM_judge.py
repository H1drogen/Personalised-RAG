import deepeval
from deepeval.test_case import LLMTestCase

def run_LLM_judge(input, actual_output, expected_output):
    test_case = LLMTestCase(
        input="I'm on an F-1 visa, gow long can I stay in the US after graduation?",
        actual_output="You can stay up to 30 days after completing your degree.",
        expected_output="You can stay up to 60 days after completing your degree.",
        retrieval_context=[
            """If you are in the U.S. on an F-1 visa, you are allowed to stay for 60 days after completing
            your degree, unless you have applied for and been approved to participate in OPT."""
        ]
    )
    return test_case


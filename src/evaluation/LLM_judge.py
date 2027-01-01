import deepeval
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.metrics import GEval

def create_accuracy_metric():
    correctness_metric = GEval(
        name="correctness",
        criteria="Determine the extent to which points found in the 'expected output' can be found in the 'actual output'",
        evaluation_steps=[
            "Check whether elements of the expected output can be found in the actual output",
            "You should penalise "],
        evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
        model='judge',
        verbose_mode=True
    )

def run_LLM_judge(input, actual_output, expected_output, context):
    test_case = LLMTestCase(
        input=input,
        actual_output=actual_output,
        expected_output=expected_output,
        retrieval_context=context
    )
    return test_case

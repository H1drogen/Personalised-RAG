from deepeval.metrics import AnswerRelevancyMetric
from deepeval.dataset import Golden
from deepeval.prompt import Prompt
from deepeval.optimizer import PromptOptimizer
from deepeval.optimizer.algorithms import GEPA

def model_callback(prompt: Prompt, golden):
    prompt_to_llm = prompt.interpolate(input=golden.input)
    return your_llm(prompt_to_llm)



def optimise(prompt: Prompt, golden: Golden):
    optimiser = PromptOptimizer(
        algorithm=GEPA(),
        optimizer_model=N/A,
        model_callback=model_callback,
        metrics=[AnswerRelevancyMetric(threshold=0.5, model=dataiku_judge, verbose_mode=True)],
    )

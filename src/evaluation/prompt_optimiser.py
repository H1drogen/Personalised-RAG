from deepeval.metrics import AnswerRelevancyMetric
from deepeval.dataset import Golden
from deepeval.prompt import Prompt
from deepeval.optimizer import PromptOptimizer
from deepeval.optimizer.algorithms import GEPA

def model_callback(prompt: Prompt, golden, llm):
    prompt_to_llm = prompt.interpolate(input=golden.input)
    return llm(prompt_to_llm)

def optimise(prompt: Prompt, golden: Golden, model):
    optimiser = PromptOptimizer(
        algorithm=GEPA(),
        optimizer_model="openai:gpt-5.5",
        model_callback=model_callback,
        metrics=[
            AnswerRelevancyMetric(threshold=0.5, model=model, verbose_mode=True),
        ],
    )

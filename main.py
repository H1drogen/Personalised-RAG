import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

from langchain_core.messages import HumanMessage

from evaluation.prompt_optimiser import model_callback
from generation.agents.agent import create_agent
from generation.agents.validation_agent import create_company_claim_validator
from common.write_to_database import save_text_file
from src.indexing import *

def main():
    load_dotenv()
    model = init_chat_model(model="openai:gpt-5.5")

    run_dir = Path("logs")
    run_dir.mkdir(parents=True, exist_ok=False)

    k = int(os.getenv('RETRIEVAL_K'))
    if k is None:
        k = 5

    config = EmbeddingConfig(
        'openai',
        openai_api_key= os.getenv('OPENAI_API_KEY'),
        openai_base_url= os.getenv('OPENAI_BASE_URL'),
        openai_model= os.getenv('OPENAI_MODEL'),

        bedrock_region_name= os.getenv('BEDROCK_REGION'),
        bedrock_profile_name= os.getenv('BEDROCK_PROFILE'),
        bedrock_model_id=os.getenv('BEDROCK_MODEL_ID')
    )
    embedding = get_embeddings(config)

    docs = load_context_docs("context/")
    docs = split_docs(docs)
    print(docs)

    retriever = create_retriever(docs, embedding, k=k)

    company_name = input("Enter the target company name: ")
    role_title = input("Enter the target role title: ")
    job_description = input("Enter the job description: ")

    retrieved_context = retriever.invoke(
        f"{job_description}\n\nFind the most relevant candidate experiences based on this job description,"
        "skills, projects, and achievements"
    )

    candidate_evidence = "\n".join([
        f"- {doc.page_content}..."
        for doc in (retrieved_context if isinstance(retrieved_context, list) else [retrieved_context])
    ])

    (run_dir / "RAG_context.txt").write_text(candidate_evidence, encoding="utf-8")

    # The below tools cannot be created because the current architecture loads context immediately into context window, instead of allowing the agent to delegate and control chunking retrieval. This is a limitation of the current implementation and will be addressed in future iterations.
    # retriever_tool = retrieve_content
    # bound_search = search_content.bind(retriever=retriever)
    PROMPTS: dict[str, str] = {}

    for path in Path('src/generation/prompts/').iterdir():
        if not path.is_dir():
            var_name = path.name
            content = path.read_text(encoding="utf-8")
            PROMPTS[var_name] = content

    SYSTEM_PROMPT = (
        PROMPTS["sys_cover_letter.txt"].format()
    )

    internet_search = {"type": "web_search"}
    agent = create_agent(SYSTEM_PROMPT, [internet_search])


    HUMAN_QUERY = PROMPTS["human_prompt.txt"].format(
        job_description=job_description,
        company_name=company_name,
        role_title=role_title,
        retrieved_context=candidate_evidence,
    )

    result = agent.invoke({"messages": [HumanMessage(content=HUMAN_QUERY)]})

    cover_letter = next(
        (msg.text for msg in reversed(result.get("messages", [])) if msg.text),
        None,
    )
    if cover_letter is None:
        raise RuntimeError("The cover-letter agent returned no text.")

    print(cover_letter)
    save_text_file(run_dir, cover_letter)

    validator = create_company_claim_validator()
    validation_prompt = PROMPTS["company_claim_validation.txt"].format(
        company_name=company_name,
        role_title=role_title,
        cover_letter=cover_letter,
    )
    validation_result = validator.invoke(
        {"messages": [HumanMessage(content=validation_prompt)]}
    )
    validation_report = next(
        (
            msg.text
            for msg in reversed(validation_result.get("messages", []))
            if msg.text
        ),
        None,
    )
    if validation_report is None:
        raise RuntimeError("The company-claim validator returned no report.")

    (run_dir / "company_claim_validation.txt").write_text(validation_report, encoding="utf-8")


def improve_prompt():
    llm_model = init_chat_model(model="openai:gpt-5.5")

    model_callback(llm_model)


if __name__ == "__main__":
    improve_prompt()
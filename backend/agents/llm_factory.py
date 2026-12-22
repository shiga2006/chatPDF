import json
import logging
import re
from typing import Any, Iterable, List

import requests
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from backend.config import settings

logger = logging.getLogger(__name__)


def _prompt_text(input_value: Any) -> str:
    if hasattr(input_value, "to_messages"):
        messages = input_value.to_messages()
    elif isinstance(input_value, list):
        messages = input_value
    else:
        return str(input_value)

    rendered_parts: List[str] = []
    for message in messages:
        role = getattr(message, "type", message.__class__.__name__.lower())
        content = getattr(message, "content", str(message))
        rendered_parts.append(f"{role}: {content}")
    return "\n".join(rendered_parts)


def _extract_user_query(prompt_text: str) -> str:
    match = re.search(r'Analyze the user query:\s*"([^"]+)"', prompt_text, re.IGNORECASE)
    if match:
        return match.group(1).strip()

    match = re.search(r"Follow-up Query:\s*(.*?)\n\nStandalone Query:", prompt_text, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()

    match = re.search(r"Question:\s*(.*?)\n\nAnswer:", prompt_text, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()

    return ""


def _split_sentences(text: str) -> List[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def _summarize_text(text: str, style: str) -> str:
    sentences = _split_sentences(re.sub(r"\s+", " ", text).strip())
    if not sentences:
        return "No content was available to summarize."

    if style == "bullet":
        return "\n".join(f"- {sentence}" for sentence in sentences[:8])

    if style == "short":
        return " ".join(sentences[:2])

    summary_lines = ["## Overview"]
    summary_lines.extend(f"- {sentence}" for sentence in sentences[:4])
    if len(sentences) > 4:
        summary_lines.append("\n## Additional Details")
        summary_lines.extend(f"- {sentence}" for sentence in sentences[4:10])
    return "\n".join(summary_lines)


def _extract_context_chunks(prompt_text: str) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    pattern = re.compile(
        r"\[(\d+)\]\s*Document:\s*(.*?)\s*\|\s*Page:\s*(\d+)\s*\nContent:\s*(.*?)(?=\n\n\[\d+\]\s*Document:|\Z)",
        re.DOTALL,
    )
    for match in pattern.finditer(prompt_text):
        chunks.append({
            "index": int(match.group(1)),
            "filename": match.group(2).strip(),
            "page": int(match.group(3)),
            "content": match.group(4).strip(),
        })
    return chunks


def _local_answer_from_context(prompt_text: str) -> str:
    question = _extract_user_query(prompt_text)
    chunks = _extract_context_chunks(prompt_text)
    if not chunks:
        return "I cannot find the answer in the uploaded documents."

    question_tokens = {
        token
        for token in re.findall(r"[a-zA-Z0-9]+", question.lower())
        if token not in {"what", "is", "the", "a", "an", "and", "or", "to", "of", "for", "in", "on", "with", "this", "that", "do", "does", "how", "who", "when", "where", "why", "compare", "summary"}
    }

    scored_chunks: list[tuple[int, dict[str, Any]]] = []
    for chunk in chunks:
        text_lower = chunk["content"].lower()
        score = sum(1 for token in question_tokens if token in text_lower or token in chunk["filename"].lower())
        scored_chunks.append((score, chunk))

    scored_chunks.sort(key=lambda item: item[0], reverse=True)
    top_chunks = [chunk for score, chunk in scored_chunks if score > 0][:2]
    if not top_chunks:
        top_chunks = [chunks[0]]

    selected_sentences: list[str] = []
    cited_indices: list[int] = []
    for chunk in top_chunks:
        sentences = _split_sentences(chunk["content"])
        if not sentences:
            continue

        best_sentence = sentences[0]
        best_score = -1
        for sentence in sentences:
            sentence_lower = sentence.lower()
            sentence_score = sum(1 for token in question_tokens if token in sentence_lower)
            if sentence_score > best_score:
                best_sentence = sentence
                best_score = sentence_score

        selected_sentences.append(best_sentence)
        cited_indices.append(chunk["index"])

    if not selected_sentences:
        selected_sentences = [_split_sentences(chunks[0]["content"])[0]]
        cited_indices = [chunks[0]["index"]]

    answer = " ".join(selected_sentences).strip()
    citations = "".join(f"[{idx}]" for idx in sorted(set(cited_indices)))
    if citations and citations not in answer:
        answer = f"{answer} {citations}".strip()
    return answer if answer else "I cannot find the answer in the uploaded documents."


def _local_response(input_value: Any) -> AIMessage:
    prompt_text = _prompt_text(input_value)
    prompt_lower = prompt_text.lower()

    if "respond only with the name of the agent" in prompt_lower:
        query = _extract_user_query(prompt_text).lower()
        if any(keyword in query for keyword in ["compare", "comparison", "versus", "difference", "similarities"]):
            return AIMessage(content="comparison_agent")
        if any(keyword in query for keyword in ["summarize", "summary", "overview", "bullet points", "executive summary"]):
            return AIMessage(content="summary_agent")
        return AIMessage(content="retrieval_agent")

    if "standalone query" in prompt_lower and "follow-up query" in prompt_lower:
        query = _extract_user_query(prompt_text)
        return AIMessage(content=query or prompt_text.strip())

    if "exactly 5 suggested questions" in prompt_lower or "suggested questions" in prompt_lower:
        filename_match = re.search(r"Document:\s*(.*?)\n", prompt_text, re.IGNORECASE)
        filename = filename_match.group(1).strip() if filename_match else "this document"
        questions = [
            f"What is {filename} about?",
            "What are the main policies or rules mentioned?",
            "What important dates, deadlines, or limits are included?",
            "Who should I contact for help or clarification?",
            "Can you summarize the key takeaways?",
        ]
        return AIMessage(content=json.dumps(questions))

    if "context chunks:" in prompt_lower and "question:" in prompt_lower:
        return AIMessage(content=_local_answer_from_context(prompt_text))

    if "compare the following documents" in prompt_lower or "comparison table" in prompt_lower:
        document_matches = re.findall(r"=== DOCUMENT: (.*?) ===\n(.*?)(?=\n\n=== DOCUMENT:|\Z)", prompt_text, re.DOTALL)
        if not document_matches:
            return AIMessage(content="Could not compare the selected documents because no content was available.")
        rows = ["| Document | Key Points |", "| --- | --- |"]
        for name, content in document_matches:
            sentences = _split_sentences(content)
            excerpt = " ".join(sentences[:2]) if sentences else "No extractable text found."
            rows.append(f"| {name.strip()} | {excerpt[:180]} |")
        return AIMessage(content="\n".join(rows))

    if "summarize the provided document text" in prompt_lower or "generate a concise" in prompt_lower or "generate a detailed" in prompt_lower:
        content_match = re.search(r"Content:\s*(.*)", prompt_text, re.IGNORECASE | re.DOTALL)
        content = content_match.group(1).strip() if content_match else prompt_text
        if "bulleted summary" in prompt_lower:
            return AIMessage(content=_summarize_text(content, "bullet"))
        if "concise, 1-2 paragraph executive summary" in prompt_lower:
            return AIMessage(content=_summarize_text(content, "short"))
        return AIMessage(content=_summarize_text(content, "detailed"))

    return AIMessage(content=_extract_user_query(prompt_text) or prompt_text.strip())


def _local_llm() -> RunnableLambda:
    return RunnableLambda(_local_response)


def _ollama_model_is_available(model_name: str, host: str) -> bool:
    base_url = host.rstrip("/")
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=3)
        if not response.ok:
            return False
        models = response.json().get("models", [])
        return any(model.get("name") == model_name for model in models)
    except Exception:
        return False

def get_llm(temperature: float = 0.0):
    """
    Returns the configured LLM instance (Ollama or OpenAI).
    """
    provider = settings.LLM_PROVIDER.lower()
    
    if provider == "openai":
        if not settings.OPENAI_API_KEY:
            logger.warning("OPENAI_API_KEY is not set but LLM_PROVIDER is 'openai'. Falling back to local rule-based responses.")
        else:
            logger.info(f"Instantiating OpenAI ChatModel with model: {settings.LLM_MODEL or 'gpt-4o-mini'}")
            return ChatOpenAI(
                model=settings.LLM_MODEL or "gpt-4o-mini",
                temperature=temperature,
                openai_api_key=settings.OPENAI_API_KEY
            )

    model_name = settings.LLM_MODEL or "llama3.2"
    if _ollama_model_is_available(model_name, settings.OLLAMA_HOST):
        logger.info(f"Instantiating Ollama ChatModel at {settings.OLLAMA_HOST} with model: {model_name}")

        try:
            return ChatOllama(
                base_url=settings.OLLAMA_HOST,
                model=model_name,
                temperature=temperature
            )
        except Exception as exc:
            logger.warning("Ollama client could not be created, falling back to local rule-based responses: %s", exc)

    logger.warning(
        "Ollama model '%s' is unavailable at %s; using local rule-based responses for localhost development.",
        model_name,
        settings.OLLAMA_HOST,
    )
    return _local_llm()

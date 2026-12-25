"""Conversational retrieval-augmented generation for technical manuals."""
from __future__ import annotations

from typing import Any, Callable

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

from config import settings
from services.keyword_search import search_keyword_assets
from services.image_retrieval import LexicalImageRetriever, is_pinout_query


def retrieve_chat_evidence(
    registry: dict[str, dict[str, dict[str, Any]]],
    query: str,
    vector_store: Any | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Combine semantic FAISS results and lexical BM25 results, removing duplicates."""
    top_k = limit or settings.retrieval_top_k
    if top_k < 1:
        raise ValueError("limit must be at least 1.")
    if not query.strip():
        return []

    evidence: list[dict[str, Any]] = []
    image_evidence: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    def add(
        content: str,
        metadata: dict[str, Any],
        method: str,
        score: float | None = None,
        *,
        image_content: bytes | None = None,
        image_format: str | None = None,
        target: list[dict[str, Any]] | None = None,
    ) -> None:
        source = str(metadata.get("source") or metadata.get("filename") or "Unknown source")
        text = str(content or "").strip()
        if not text and image_content:
            text = f"Original image retrieved from {source}."
        if not text:
            return
        page = str(metadata.get("page", metadata.get("pages", "")))
        key = (source.casefold(), page, text[:180].casefold())
        if key in seen:
            return
        seen.add(key)
        (target if target is not None else evidence).append({
            "content": text,
            "metadata": dict(metadata),
            "source": source,
            "page": page,
            "method": method,
            "score": score,
            "image_content": image_content,
            "image_format": image_format,
        })

    # Semantic retrieval is preferred when an indexed FAISS store is available.
    if vector_store is not None:
        try:
            for document in vector_store.similarity_search(query, k=top_k):
                add(document.page_content, document.metadata or {}, "semantic")
        except Exception:
            # Lexical retrieval remains available if the vector index is stale or unavailable.
            pass

    lexical = search_keyword_assets(registry, query, limit=top_k)
    for result in lexical:
        content = result.get("matched_row") or result.get("snippet") or result.get("content", "")
        add(content, result.get("metadata") or {}, "BM25", result.get("score"))

    # Images are retrieved independently from their searchable descriptions and
    # captions. The original bytes travel with the evidence for citation rendering.
    # Pinout requests are singular and safety-relevant: return only the
    # strongest figure-level match rather than a gallery of weak candidates.
    image_limit = 1 if is_pinout_query(query) else top_k
    image_results = LexicalImageRetriever().retrieve(
        registry.get("images", {}), query, limit=image_limit
    )
    for result in image_results:
        metadata = dict(result.get("metadata") or {})
        metadata["unit_type"] = "image"
        description = result.get("snippet") or metadata.get("description") or metadata.get("caption")
        add(
            str(description or "").strip(),
            metadata,
            "image-BM25",
            result.get("score"),
            image_content=result.get("content"),
            image_format=result.get("image_format"),
            target=image_evidence,
        )

    # Keep image matches in a separate quota. Otherwise semantic/text results
    # can fill the global evidence limit and silently discard the actual figures.
    return evidence[: max(top_k * 2, top_k)] + image_evidence[:top_k]


def _history_messages(history: list[dict[str, str]], max_turns: int = 8) -> list[Any]:
    """Convert the latest user/assistant turns into LangChain messages."""
    messages: list[Any] = []
    for item in history[-(max_turns * 2):]:
        role = item.get("role")
        content = item.get("content", "")
        if not content:
            continue
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


def answer_with_rag(
    question: str,
    history: list[dict[str, str]],
    registry: dict[str, dict[str, dict[str, Any]]],
    vector_store: Any | None = None,
    *,
    llm: Any | None = None,
    on_token: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Answer one chat turn using retrieved manual evidence and conversation history."""
    query = question.strip()
    if not query:
        raise ValueError("Please enter a question.")
    if llm is None:
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not configured.")
        llm = ChatOpenAI(
            model=settings.chat_model or "gpt-4o-mini",
            api_key=settings.openai_api_key,
            temperature=0,
            streaming=on_token is not None,
        )

    chat_history = _history_messages(history)
    standalone_query = query
    if chat_history:
        rewrite_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Rewrite the latest user message as a standalone search query for a technical manual. "
             "Use conversation history only to resolve references. Return only the query; do not answer."),
            MessagesPlaceholder("chat_history"),
            ("human", "{question}"),
        ])
        standalone_query = (
            rewrite_prompt | llm | StrOutputParser()
        ).invoke({"chat_history": chat_history, "question": query}).strip() or query

    evidence = retrieve_chat_evidence(
        registry, standalone_query, vector_store=vector_store
    )
    context_parts = []
    sources = []
    for index, item in enumerate(evidence, start=1):
        metadata = item["metadata"]
        location = (
            f"Page {metadata['page']}" if metadata.get("page") is not None
            else (
                "Pages " + ", ".join(map(str, metadata["pages"]))
                if metadata.get("pages")
                else (
                    "Image index " + ", ".join(map(str, metadata["image_indices"]))
                    if metadata.get("image_indices")
                    else "Location not recorded"
                )
            )
        )
        source = {
            "id": f"S{index}",
            "source": item["source"],
            "location": location,
            "citation": f"{item['source']} · {location}",
            "method": item["method"],
            "metadata": metadata,
        }
        if item.get("image_content"):
            source["image_content"] = item["image_content"]
            source["image_format"] = item.get("image_format", "png")
        sources.append(source)
        context_parts.append(
            f"[S{index}] Source: {source['citation']}\n"
            f"Evidence type: {metadata.get('unit_type', 'document content')}\n"
            f"Content:\n{item['content']}"
        )

    context = "\n\n---\n\n".join(context_parts) if context_parts else "No relevant passages were retrieved."
    answer_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are M2AI, an assistant for technical manuals and engineering documents. "
         "Answer the user's question using the retrieved evidence below. "
         "Do not invent specifications, procedures, connector pinouts, limits, or safety steps. "
         "If the evidence is insufficient, say exactly what could not be found and ask for the relevant manual/page. "
         "Cite factual statements with source labels such as [S1] or [S2]. "
         "If sources disagree, explain the conflict instead of silently choosing one. "
         "Distinguish direct evidence from your explanation.\n\n"
         "RETRIEVED EVIDENCE:\n{context}"),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ])
    answer_chain = answer_prompt | llm | StrOutputParser()
    answer_inputs = {
        "context": context,
        "chat_history": chat_history,
        "question": query,
    }
    if on_token is None:
        answer = answer_chain.invoke(answer_inputs).strip()
    else:
        answer_parts: list[str] = []
        for token in answer_chain.stream(answer_inputs):
            if token:
                answer_parts.append(token)
                on_token(token)
        answer = "".join(answer_parts).strip()

    return {
        "answer": answer,
        "sources": sources,
        "retrieval_query": standalone_query,
        "retrieval_count": len(evidence),
        "model": settings.chat_model or "gpt-4o-mini",
    }

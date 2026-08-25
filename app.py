"""Streamlit UI for the private company-document RAG chatbot."""

import streamlit as st

import config
from rag_engine import GroundedRagEngine


st.set_page_config(
    page_title="Company Document Assistant",
    page_icon="🔒",
    layout="wide",
)

st.title("🔒 Private Company Document Assistant")
st.caption(
    "Answers are restricted to your locally indexed documents. "
    "No data is sent to external APIs."
)


@st.cache_resource
def get_chat() -> GroundedRagEngine:
    """Load RAG engine once per session."""
    return GroundedRagEngine()


chat = get_chat()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display conversation history
for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar=message.get("avatar")):
        st.markdown(message["content"])
        if "metadata" in message:
            with st.expander(f"📊 Confidence: {message['metadata']['confidence']}"):
                st.write(f"**Top Score:** {message['metadata']['top_score']:.3f}")
                st.write(f"**Retrieved Chunks:** {message['metadata']['num_results']}")

# Chat input
question = st.chat_input("Ask about the indexed documents...")

if question:
    # Display user message
    st.session_state.messages.append(
        {"role": "user", "content": question, "avatar": "🙋"}
    )
    with st.chat_message("user", avatar="🙋"):
        st.markdown(question)

    # Generate answer
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Searching documents and generating answer..."):
            try:
                answer, chunks, metrics = chat.answer(question)
                st.markdown(answer)

                # Display confidence metrics
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    confidence_color = {
                        "high": "🟢",
                        "medium": "🟡",
                        "low": "🟠",
                        "insufficient": "🔴",
                    }.get(metrics["confidence_level"], "❓")
                    st.metric("Confidence", confidence_color + " " + metrics["confidence_level"])

                with col2:
                    st.metric("Top Score", f"{metrics['top_score']:.3f}")

                with col3:
                    st.metric("Retrieved Chunks", metrics["num_results"])

                with col4:
                    if "error" not in metrics:
                        st.metric("Model", metrics.get("model", "ollama")[:15])

                # Show retrieved sources
                if chunks:
                    with st.expander(f"📑 Retrieved Sources ({len(chunks)})", expanded=False):
                        for i, chunk in enumerate(chunks, 1):
                            source = chunk["metadata"].get("source", "unknown")
                            heading = chunk["metadata"].get("heading_path", "")
                            page = chunk["metadata"].get("page_number", "?")
                            rerank = chunk.get("rerank_score", 0.0)

                            with st.expander(f"Ref {i}: {source.split('/')[-1]} (score: {rerank:.3f})"):
                                st.caption(f"**Section:** {heading}")
                                st.caption(f"**Page:** {page}")
                                st.text_area(
                                    "Content",
                                    chunk["text"],
                                    height=150,
                                    disabled=True,
                                    key=f"source_{i}",
                                )

            except Exception as e:
                answer = f"❌ Error generating answer: {e}"
                st.error(answer)

    # Store in history
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "avatar": "🤖",
            "metadata": {
                "confidence": metrics.get("confidence_level", "unknown"),
                "top_score": metrics.get("top_score", 0.0),
                "num_results": metrics.get("num_results", 0),
            },
        }
    )

# Sidebar with info
with st.sidebar:
    st.header("Configuration")
    st.info(
        f"""**Active Settings:**

    🤖 **LLM:** {config.OLLAMA_MODEL}

    🔍 **Embedding:** {config.EMBEDDING_MODEL}

    📊 **Vector Store:** {config.VECTOR_STORE_DIR}

    📄 **Min Score:** {config.MIN_RETRIEVAL_SCORE}

    🔄 **Hybrid Agreement:** {'✓' if config.REQUIRE_HYBRID_AGREEMENT else '✗'}
    """
    )

    st.divider()

    st.subheader("About")
    st.caption(
        "Private RAG chatbot with hierarchical chunking, "
        "BM25 + semantic hybrid search, cross-encoder reranking, "
        "and hallucination reduction."
    )

    st.divider()

    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

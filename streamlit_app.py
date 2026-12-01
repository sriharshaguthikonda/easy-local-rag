import base64
import inspect
import json
import os
import threading
import webbrowser
from datetime import datetime
from functools import partial
from html import escape
from pathlib import Path
from typing import NamedTuple

import streamlit as st
from dotenv import load_dotenv

from conversation_import import apply_uploaded_conversation
from generation_models import GenerationError, _cancel_requested, groq_router, ollama_router
from chroma_hybrid_retrieval import ChromaAccessError, ChromaSelection
from embedding_contract import EmbeddingContractError
from offline_search import open_local_collection, reader_error_message, search_documents
from rag_config import chroma_target
from streamlit_tts import MAX_AUDIO_BYTES, MAX_SPEECH_CHARS, SpeechWorker
from rag_prompting import (
    AnswerPreparationError,
    AnswerResult,
    AnswerStatus,
    PreparedAnswer,
    build_numbered_sources,
    context_from_sources,
    generate_structural_answer,
    prepare_structural_answer,
)


DEFAULT_MODELS = {"groq": "llama-3.3-70b-versatile", "ollama": "phi-3"}
GENERATION_LABELS = {"groq": "Groq", "ollama": "Ollama", "offline": "Offline search"}
_SPEECH_CACHE_THRESHOLD = 4 * ((MAX_AUDIO_BYTES + 2) // 3) + 100_000


def _require_rag_backend():
    import streamlit_groq_lama_chromadb_RAG_ETTS as rag_backend

    return rag_backend


def _bound_retriever(selection):
    backend = _require_rag_backend()
    return partial(backend.get_relevant_context_hybrid, selected_collection=selection)


def get_relevant_context_hybrid(prompt, **options):
    return _bound_retriever(_session_collection())(prompt, **options)


def chroma_configuration():
    """Return the explicitly configured local store without opening Chroma."""
    return chroma_target("./chroma", "html_chunks_temp")


def clear_search_evidence():
    """Drop evidence tied to a failed or replaced selection, keeping chat history."""
    st.session_state["current_sources"] = []
    st.session_state["current_citations"] = []


def _synchronize_chroma_scope():
    key = chroma_configuration()
    prior = st.session_state.get("chroma_selection_key")
    if prior is not None and prior != key:
        _clear_session_selection()
    st.session_state["chroma_selection_key"] = key
    return key


def _clear_session_selection():
    request_generation_cancel()
    st.session_state["chroma_selection"] = None
    clear_search_evidence()
    _stop_speech()


def _session_collection():
    path, name = _synchronize_chroma_scope()
    selection = st.session_state.get("chroma_selection")
    if selection is None:
        selection = open_local_collection(path, name)
        st.session_state["chroma_selection"] = selection
    return selection


def ensure_tts_worker():
    worker = st.session_state.get("speech_worker")
    if worker is None:
        worker = SpeechWorker()
        st.session_state["speech_worker"] = worker
    return worker


def _stop_speech():
    worker = st.session_state.get("speech_worker")
    if worker is not None:
        worker.stop()


def _conversation_import_completed(message):
    _stop_speech()
    st.success(message)


def _speech_transport_available():
    try:
        return int(st.get_option("global.minCachedMessageSize")) >= _SPEECH_CACHE_THRESHOLD
    except (RuntimeError, TypeError, ValueError, OverflowError):
        return False


def _render_speech():
    worker = st.session_state.get("speech_worker")
    if worker is None or not st.session_state.get("allow_local_speech"):
        return
    if not _speech_transport_available():
        worker.stop()
        return
    speech = worker.result()
    if speech is None:
        return
    if speech.status == "pending":
        st.caption("Preparing local audio…")
    elif st.session_state.get("speech_polling"):
        st.session_state.speech_polling = False
        st.rerun()
    elif speech.audio:
        st.caption("Latest answer audio")
        encoded = base64.b64encode(speech.audio).decode("ascii")
        # With the cache guard above, the data URL travels only in this session's
        # WebSocket. A byte payload would use Streamlit's shared HTTP media store.
        st.audio("data:audio/wav;base64," + encoded, autoplay=False)
    else:
        st.caption("Local audio is unavailable. Check the system speech engine and try a new answer.")


def _initialize_session():
    defaults = {
        "conversation_history": [],
        "chat_input_key": 0,
        "message_timestamps": [],
        "allow_local_speech": False,
        "current_sources": [],
        "current_citations": [],
        "favorite_responses": [],
        "tags": {},
        "generation_provider": "offline",
        "strict_generation_model": False,
        "generation_routers": {},
        "generation_job": None,
        "last_generation_error": None,
        "last_generation_warning": None,
        "last_model_status": None,
        "last_answer_result": None,
        "chroma_selection": None,
        "chroma_selection_key": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _session_router(provider):
    routers = st.session_state.setdefault("generation_routers", {})
    if provider not in routers:
        load_dotenv()
        routers[provider] = groq_router() if provider == "groq" else ollama_router()
    return routers[provider]


def _generation_settings(*, active=False):
    provider = st.selectbox(
        "Provider / mode", tuple(GENERATION_LABELS),
        format_func=GENERATION_LABELS.__getitem__, key="generation_provider",
        disabled=active,
    )
    if provider == "offline":
        return provider, None, None, False

    routers = st.session_state.setdefault("generation_routers", {})
    router = routers.get(provider) if active else _session_router(provider)
    key = f"generation_model_{provider}"
    saved = st.session_state.setdefault(key, DEFAULT_MODELS[provider])
    refresh = st.button(
        "Refresh model catalogue",
        key=f"refresh_models_{provider}",
        disabled=active,
    )
    missing_status = "unavailable"
    if active:
        catalogue = list(
            st.session_state.get(f"generation_catalogue_{provider}", [])
        )
    else:
        try:
            catalogue = [profile.id for profile in router.catalogue(refresh=refresh)]
            st.session_state[f"generation_catalogue_{provider}"] = list(catalogue)
            if not catalogue:
                st.warning("The provider returned an empty generation model catalogue.")
        except GenerationError as error:
            st.warning(str(error))
            catalogue = []
            missing_status = "unverified"

    def label(model_id):
        return model_id if model_id in catalogue else f"{model_id} (saved, {missing_status})"

    options = list(dict.fromkeys([saved, *catalogue]))
    preferred = st.selectbox(
        "Preferred generation model",
        options,
        format_func=label,
        key=f"model_menu_{provider}",
        disabled=active,
    )
    st.session_state[key] = preferred
    strict = st.checkbox("Strict model pin", key="strict_generation_model", disabled=active)
    return provider, router, preferred, strict


def _configure_page():
    st.set_page_config(
        page_title="RAG Chat Assistant",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Custom CSS for styling
    st.markdown(
        """
<style>
    .stTextInput:focus {
        box-shadow: 0 0 3px #4CAF50;
    }
    .message-container {
        padding: 10px;
        margin: 5px 0;
        border-radius: 5px;
    }
    .user-message {
        background-color: #e6f3ff;
    }
    .assistant-message {
        background-color: #f0f0f0;
    }
    .metadata {
        font-size: 0.8em;
        color: #666;
    }
    .copy-button {
        float: right;
    }
</style>
    """,
        unsafe_allow_html=True,
    )


def retrieve_numbered_sources(prompt, *, retrieve=None, **kwargs):
    lookup = retrieve if retrieve is not None else get_relevant_context_hybrid
    try:
        signature = inspect.signature(lookup)
    except (TypeError, ValueError):
        signature = None
    if signature is not None and not any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    ):
        accepted = set(signature.parameters)
        kwargs = {key: value for key, value in kwargs.items() if key in accepted}
    joined_context, retrieved_sources = lookup(prompt, **kwargs)
    numbered_sources = build_numbered_sources(retrieved_sources)
    structured_context = context_from_sources(numbered_sources)
    if joined_context != structured_context:
        raise ValueError("Retrieved context does not match structured sources")
    return structured_context, numbered_sources


def process_chat_mode(
    prompt,
    mode,
    *,
    retrieve=None,
    rewrite=True,
    router=None,
    strict=False,
    cancelled=None,
):
    """Choose retrieval settings and a trusted task instruction for the current mode."""
    prefixes = {
        "Focused Search": "Focusing on most relevant sources:",
        "Brain Dump": "Drawing from multiple sources:",
        "Summary": "Please summarize the following context:",
    }
    settings = {
        "Focused Search": {"top_k": 3, "alpha": 0.9, "beta": 0.1},
        "Brain Dump": {
            "top_k": 10, "additional_unique_files": 10, "alpha": 0.6,
            "beta": 0.4, "lambda_mmr": 0.7,
        },
    }
    retrieval_options = {
        "rewrite": rewrite,
        **settings.get(mode, {"top_k": 5}),
    }
    if router is not None:
        retrieval_options["router"] = router
    if strict:
        retrieval_options["strict"] = True
    if cancelled is not None:
        retrieval_options["cancelled"] = cancelled
    context, sources = retrieve_numbered_sources(
        prompt, retrieve=retrieve, **retrieval_options
    )
    return context, prefixes.get(mode, ""), sources


class _PreparedGeneration(NamedTuple):
    context: str
    metadata: list
    answer: PreparedAnswer | None
    error: AnswerResult | None
    request: dict


def _prepare_generation(
    user_input,
    system_message,
    temperature,
    mode,
    context_window,
    *,
    provider,
    preferred,
    router,
    strict,
    retrieve,
    conversation_history,
    cancelled=None,
):
    """Retrieve evidence and build the bounded request exactly once."""

    selected = preferred if preferred is not None else DEFAULT_MODELS[provider]
    context, task_instruction, metadata = process_chat_mode(
        user_input,
        mode,
        retrieve=retrieve,
        rewrite=provider == "groq",
        router=router,
        strict=strict,
        cancelled=cancelled,
    )
    history = list(conversation_history)
    if context_window is not None and len(history) % 2 == 0 and all(
        isinstance(turn, dict) and turn.get("role") == ("assistant" if i % 2 else "user")
        for i, turn in enumerate(history)
    ):
        history = history[-2 * context_window:] if context_window > 0 else []
    try:
        answer = prepare_structural_answer(
            system_message, user_input, metadata, history, task_instruction=task_instruction,
        )
    except AnswerPreparationError as error:
        return _PreparedGeneration(
            context, metadata, None, AnswerResult(error.status, provider=provider), {},
        )
    request = {
        "preferred": selected,
        "strict": strict,
        "temperature": temperature,
    }
    return _PreparedGeneration(context, answer.evidence.sources, answer, None, request)


def _publish_answer(result, metadata, user_input, provider):
    state = st.session_state
    state.last_answer_result = result
    state.current_sources = metadata
    state.current_citations = []
    state.last_generation_error = None
    state.last_generation_warning = None
    if not result.accepted:
        state.last_model_status = None
        state.last_generation_error = result.message
        st.error(result.message)
        return

    status = f"{provider.capitalize()} · Used {result.actual_model}"
    if result.reason:
        status += f" · Preferred {result.preferred_model} · {result.reason}"
    state.last_model_status = status
    state.current_citations = sorted({excerpt.alias for excerpt in result.excerpts})
    st.caption(status)
    if result.admission is not None and result.admission.history_turns_removed:
        st.info("Earlier conversation turns were omitted to fit the input budget.")
    st.empty().text(result.text)
    state.conversation_history.extend([
        {"role": "user", "content": user_input},
        result.assistant_turn(),
    ])
    if provider == "groq" and state.get("allow_local_speech") is True:
        ensure_tts_worker().submit(result.text)


def _generate_prepared(router, prepared, provider, cancelled):
    if _cancel_requested(cancelled):
        return AnswerResult(
            AnswerStatus.CANCELLED, prepared.answer.evidence if prepared.answer else None,
            provider=provider,
        )
    if prepared.error is not None:
        return prepared.error
    return generate_structural_answer(
        router, prepared.answer, provider=provider, cancelled=cancelled, **prepared.request,
    )


def chat_with_model(
    user_input, system_message, temperature=0.7, mode="Standard", context_window=5,
    *, provider="groq", preferred=None, router=None, strict=False, retrieve=None,
    cancelled=None,
):
    try:
        if _cancel_requested(cancelled):
            result = AnswerResult(AnswerStatus.CANCELLED, provider=provider)
            _publish_answer(result, [], user_input, provider)
            return None, None, None
        selected_router = router if router is not None else _session_router(provider)
        prepared = _prepare_generation(
            user_input,
            system_message,
            temperature,
            mode,
            context_window,
            provider=provider,
            preferred=preferred,
            router=selected_router,
            strict=strict,
            retrieve=retrieve,
            conversation_history=st.session_state.conversation_history,
            cancelled=cancelled,
        )
    except Exception:
        status = AnswerStatus.CANCELLED if _cancel_requested(cancelled) else AnswerStatus.INSUFFICIENT_EVIDENCE
        _publish_answer(AnswerResult(status, provider=provider), [], user_input, provider)
        return None, None, None

    result = _generate_prepared(selected_router, prepared, provider, cancelled)
    if _cancel_requested(cancelled):
        result = AnswerResult(AnswerStatus.CANCELLED, result.evidence, provider=provider)
    _publish_answer(result, prepared.metadata, user_input, provider)
    if not prepared.metadata and result.status is AnswerStatus.INSUFFICIENT_EVIDENCE:
        return None, None, None
    return prepared.context, result.text if result.accepted else None, prepared.metadata


class GenerationJob:
    """One worker outcome, claimed once by the Streamlit session."""

    def __init__(self, question, provider):
        self.question = question
        self.provider = provider
        self.cancel_event = threading.Event()
        self.lock = threading.Lock()
        self.outcome = None
        self.published = False
        self.thread = None
        self.selection = None
        self.selection_key = None
        self.access_error = None

    def take_outcome(self):
        with self.lock:
            if self.outcome is None or self.published:
                return None
            self.published = True
            prepared, result = self.outcome
            if self.cancel_event.is_set():
                result = AnswerResult(AnswerStatus.CANCELLED, result.evidence, provider=self.provider)
            return prepared, result


def _run_generation_job(job, router, **request):
    prepared = None
    try:
        if job.cancel_event.is_set():
            result = AnswerResult(AnswerStatus.CANCELLED, provider=job.provider)
        else:
            prepared = _prepare_generation(
                job.question, provider=job.provider, router=router,
                cancelled=job.cancel_event.is_set, **request,
            )
            result = _generate_prepared(router, prepared, job.provider, job.cancel_event.is_set)
    except (ChromaAccessError, EmbeddingContractError) as error:
        job.access_error = error
        result = AnswerResult(AnswerStatus.INSUFFICIENT_EVIDENCE, provider=job.provider)
    except Exception as error:
        if prepared is None and isinstance(error.__cause__, EmbeddingContractError):
            job.access_error = error.__cause__
        status = AnswerStatus.PROVIDER_FAILED if prepared else AnswerStatus.INSUFFICIENT_EVIDENCE
        result = AnswerResult(status, provider=job.provider)
    with job.lock:
        job.outcome = prepared, result


def _active_generation_job():
    return st.session_state.get("generation_job")


def start_generation_job(
    user_input, system_message, temperature=0.7, mode="Standard", context_window=5,
    *, provider="groq", preferred=None, router=None, strict=False, retrieve=None,
):
    """Start one non-blocking generation per Streamlit session."""
    if (active := _active_generation_job()) is not None:
        return active
    job = GenerationJob(user_input, provider)
    if retrieve is None:
        job.selection = _session_collection()
        job.selection_key = st.session_state.get("chroma_selection_key")
        retrieve = _bound_retriever(job.selection)
    selected_router = router if router is not None else _session_router(provider)
    job.thread = threading.Thread(
        target=_run_generation_job,
        args=(job, selected_router),
        kwargs={
            "system_message": system_message,
            "temperature": temperature,
            "mode": mode,
            "context_window": context_window,
            "preferred": preferred,
            "strict": strict,
            "retrieve": retrieve,
            "conversation_history": list(st.session_state.conversation_history),
        },
        daemon=True,
        name="streamlit-generation",
    )
    st.session_state.generation_job = job
    st.session_state.last_generation_error = None
    st.session_state.last_generation_warning = None
    job.thread.start()
    return job


def request_generation_cancel(job=None):
    """Set the cancellation signal while a provider call is in progress."""
    job = job or _active_generation_job()
    if job is None:
        return False
    with job.lock:
        if job.published:
            return False
        job.cancel_event.set()
        return True


def _generation_observer_impl():
    job = _active_generation_job()
    if job is None:
        return
    outcome = job.take_outcome()
    if outcome is None:
        st.button(
            "Cancel generation",
            key="cancel_active_generation",
            on_click=request_generation_cancel,
            disabled=job.cancel_event.is_set(),
        )
        st.caption("Cancellation requested." if job.cancel_event.is_set() else "Generation in progress…")
        return

    prepared, result = outcome
    st.session_state.generation_job = None
    try:
        if job.selection is not None and (
            job.selection_key != chroma_configuration()
            or job.selection is not st.session_state.get("chroma_selection")
        ):
            clear_search_evidence()
        else:
            if job.access_error is not None:
                raise job.access_error
            if job.selection is not None:
                job.selection.validate()
            sources = prepared.metadata if prepared is not None else []
            _publish_answer(result, sources, job.question, job.provider)
    except Exception as error:
        clear_search_evidence()
        st.session_state.last_generation_error = reader_error_message(error)
    finally:
        rerun = getattr(st, "rerun", None)
        if callable(rerun):
            rerun()


def _background_observer_impl():
    if _active_generation_job() is not None:
        with st.chat_message("assistant"):
            _generation_observer_impl()
    _render_speech()


_fragment = getattr(st, "fragment", None)
_background_idle = _fragment()(_background_observer_impl) if _fragment else _background_observer_impl
_background_poll = _fragment(run_every=0.25)(_background_observer_impl) if _fragment else _background_idle


def _observe_background():
    worker = st.session_state.get("speech_worker")
    speech = worker.result() if worker is not None and st.session_state.get("allow_local_speech") else None
    st.session_state.speech_polling = speech is not None and speech.status == "pending"
    # Keep the same fragment ID and container on every run. A timer callback
    # already queued before a full rerun still has a registered fragment.
    if _active_generation_job() is not None or st.session_state.speech_polling:
        _background_poll()
    else:
        _background_idle()


def _offline_sources(query):
    collection = _session_collection()
    matches = search_documents(collection, query)
    if not matches and isinstance(collection, ChromaSelection) and collection.count() == 0:
        raise ChromaAccessError("empty_collection")
    return build_numbered_sources([
        {
            **record["metadata"],
            "file_name": record["metadata"].get("file_name") or "unknown",
            "collection_id": record["collection_id"],
            "chunk_id": record["chunk_id"],
            "document": record["document"],
            "relevance_score": record["relevance_score"],
        }
        for record in matches
    ])


def generate_word_cloud(text):
    """Generate word cloud from text"""
    from wordcloud import WordCloud

    wordcloud = WordCloud(width=800, height=400, background_color="white").generate(
        text
    )
    return wordcloud


def analyze_conversation_metrics():
    """Analyze conversation patterns and metrics"""
    metrics = {
        "total_messages": len(st.session_state.conversation_history),
        "avg_response_time": 0,
        "topic_distribution": {},
        "source_usage": {},
    }
    return metrics


def open_file(path):
    """Safely open a file using the default system application"""
    try:
        # Convert path to proper URI format
        file_path = Path(path).resolve()
        if not file_path.exists():
            st.error("The selected file was not found.")
            return False

        if os.name == "nt":  # Windows
            os.startfile(file_path)
        else:  # Linux/Mac
            webbrowser.open(f"file://{file_path}")
        return True
    except Exception as e:
        st.error("The selected file could not be opened.")
        st.text(str(e))
        return False


def render_source_documents(metadata, cited_ids):
    source_map = {meta.get("citation_id"): meta for meta in metadata}
    ids_to_render = cited_ids or sorted(source_map.keys())

    with st.expander("Source Documents 📚", expanded=False):
        for citation_id in ids_to_render:
            meta = source_map.get(citation_id)
            if not meta:
                continue
            file_path = Path(meta.get("file_path") or meta["file_name"])
            st.text(f"[{citation_id}] {file_path.name}")

            col1, col2 = st.columns([1, 1])
            with col1:
                if st.button(
                    "📂 Open File",
                    key=f"open_{citation_id}_{hash(str(file_path))}",
                ):
                    open_file(file_path)
            with col2:
                show_path = st.button(
                    "📋 Show Path",
                    key=f"show_path_{citation_id}_{hash(str(file_path))}",
                )
            if show_path:
                st.code(str(file_path), language=None)

            st.markdown("**Excerpt:**")
            st.text(meta["document"])
            st.markdown("---")


def main():
    _configure_page()
    _initialize_session()
    _synchronize_chroma_scope()
    active_job = _active_generation_job()
    sources_col, main_col, analytics_col = st.columns([1, 2, 1])

    # Initialize all settings first in the sidebar
    with st.sidebar:
        st.title("Settings ⚙️")
        st.caption("Use an existing Chroma store or ingest documents first. Set EASY_RAG_CHROMA_DIR and EASY_RAG_CHROMA_COLLECTION to select a store.")
        st.button("Reconnect Chroma on next query", on_click=_clear_session_selection, disabled=active_job is not None)
        provider, router, preferred, strict = _generation_settings(
            active=active_job is not None
        )
        if provider != "offline" and st.session_state.last_model_status:
            st.caption(f"Last answer · {st.session_state.last_model_status}")

        # System Message
        system_message = st.text_area(
            "System Message",
            "You are a helpful assistant. Give precise and concise answers from the context.",
            help="Define the AI's persona and behavior",
        )

        # Chat Mode Settings
        st.markdown("### Chat Mode Settings")
        chat_mode = st.selectbox(
            "Chat Mode",
            ["Standard", "Focused Search", "Brain Dump", "Summary"],
            help="""
            - Standard: Regular chat with balanced context
            - Focused Search: More specific, targeted responses
            - Brain Dump: Broader context from more sources
            - Summary: Summarize information from sources
            """,
        )

        # Context Window
        context_window = st.slider(
            "History turns", 1, 10, 5, help="Maximum previous question and answer pairs to consider"
        )

        # Model settings
        temperature = st.slider(
            "Temperature",
            0.0,
            1.0,
            0.7,
            help="Higher values make responses more creative",
        )

        allow_speech = False
        if provider == "groq":
            private_audio = _speech_transport_available()
            allow_speech = st.toggle(
                "Enable local speech", key="enable_local_speech_widget", disabled=not private_audio,
                help=f"Prepare the first {MAX_SPEECH_CHARS} characters of each accepted answer "
                     "using the system speech engine. Play the audio in this browser.",
            )
            allow_speech = allow_speech and private_audio
            if not private_audio:
                st.caption("Run Streamlit from the checkout root to enable private audio delivery.")
        st.session_state.allow_local_speech = allow_speech
        if not allow_speech:
            _stop_speech()

    # Export/Import Conversations
    with st.sidebar.expander("Conversation Management"):
        if st.button("Export Conversation"):
            conversation_data = {
                # Keep the fixed two-field conversation import format.
                "history": [
                    {"role": turn["role"], "content": turn["content"]}
                    for turn in st.session_state.conversation_history
                ],
                "sources": st.session_state.current_sources,
                "tags": st.session_state.tags,
                "favorites": st.session_state.favorite_responses,
            }
            st.download_button(
                "Download Conversation",
                data=json.dumps(conversation_data),
                file_name="conversation_export.json",
            )

        uploaded_file = st.file_uploader(
            "Import Conversation", disabled=active_job is not None
        )
        if active_job is not None:
            uploaded_file = None
        if uploaded_file:
            apply_uploaded_conversation(
                uploaded_file, st.session_state, st.warning, _conversation_import_completed
            )

    # Now handle the column content
    with sources_col:
        st.sidebar.title("Knowledge Base 📚")

        # Source Management
        with st.sidebar.expander("Source Filters", expanded=False):
            # File type filter
            file_types = st.multiselect("File Types", [".txt", ".pdf", ".md", ".html"])

            # Date range filter
            date_range = st.date_input("Date Range", [])

            # Search within sources
            source_search = st.text_input("Search Sources")

        with st.sidebar.expander("Active Sources", expanded=True):
            for source in st.session_state.current_sources:
                source_key = f"{source.get('collection_id')}_{source.get('chunk_id')}_{source['citation_id']}"
                st.text(source["file_name"])
                tags = st.text_input("Tags", key=f"source_tags_{source_key}")
                if st.button("Save Tags", key=f"save_source_tags_{source_key}"):
                    st.session_state.tags[source["file_name"]] = tags.split(",")

                if st.button("⭐ Favorite", key=f"favorite_source_{source_key}"):
                    if source not in st.session_state.favorite_responses:
                        st.session_state.favorite_responses.append(source)

    with main_col:
        st.title("RAG Chat Assistant 🤖")
        chat_area = st.container()
        background_area = st.container()
        source_area = st.container()

    with chat_area:
        if active_job is None and st.session_state.get("last_generation_error"):
            st.error(st.session_state.last_generation_error)
            st.session_state.last_generation_error = None

        for message in st.session_state.conversation_history:
            with st.chat_message(message["role"]):
                st.text(message["content"])
        if active_job is None and provider != "offline":
            if warning := st.session_state.get("last_generation_warning"):
                st.warning(warning)

        # Chat input
        prompt = st.chat_input(
            "Search local documents..." if provider == "offline" else "Enter your message...",
            key=f"chat_input_{st.session_state.chat_input_key}",
            disabled=active_job is not None,
        )

        metadata = None
        cited_ids = []
        if prompt:
            _stop_speech()
            clear_search_evidence()
            with st.chat_message("user"):
                st.text(prompt)
                st.session_state.message_timestamps.append(datetime.now())

            if provider == "offline":
                with st.chat_message("assistant"):
                    try:
                        metadata = _offline_sources(prompt)
                    except Exception as error:
                        clear_search_evidence()
                        st.error(reader_error_message(error))
                        metadata = []
                    else:
                        if not metadata:
                            st.info("No matching local documents.")
            elif active_job is None:
                try:
                    active_job = start_generation_job(
                        prompt,
                        system_message,
                        temperature,
                        chat_mode,
                        context_window,
                        provider=provider,
                        preferred=preferred,
                        router=router,
                        strict=strict,
                    )
                except Exception as error:
                    with st.chat_message("assistant"):
                        st.error(reader_error_message(error))
        elif active_job is not None:
            with st.chat_message("user"):
                st.text(active_job.question)

    with background_area:
        _observe_background()

    with source_area:
        if metadata:
            st.session_state.current_sources = metadata
            st.session_state.current_citations = []
            render_source_documents(metadata, cited_ids)
        elif _active_generation_job() is None and st.session_state.current_sources:
            render_source_documents(
                st.session_state.current_sources,
                st.session_state.get("current_citations", []),
            )

    with analytics_col:
        st.title("Analytics 📊")

        # Conversation Analytics
        with st.expander("Conversation Metrics"):
            metrics = analyze_conversation_metrics()
            st.metric("Total Messages", metrics["total_messages"])
            st.metric("Avg Response Time", f"{metrics['avg_response_time']:.2f}s")

        if provider != "offline":
            # Source Usage Visualization
            with st.expander("Source Usage"):
                if st.session_state.current_sources:
                    import pandas as pd
                    import plotly.express as px

                    source_data = pd.DataFrame(st.session_state.current_sources)
                    if {"score", "file_name"}.issubset(source_data.columns):
                        source_data["file_name"] = source_data["file_name"].map(escape)
                        fig = px.pie(source_data, values="score", names="file_name")
                        st.plotly_chart(fig)

            # Topic Analysis
            with st.expander("Topic Analysis"):
                if st.session_state.conversation_history:
                    all_text = " ".join(
                        [msg["content"] for msg in st.session_state.conversation_history]
                    )
                    wordcloud = generate_word_cloud(all_text)
                    st.image(wordcloud.to_array())

    # Keyboard Shortcuts Help
    with st.sidebar.expander("Keyboard Shortcuts ⌨️"):
        st.markdown("""
        - `/` : Focus chat input
        - `Ctrl+S` : Save current conversation
        - `Ctrl+F` : Search in conversation
        - `Ctrl+B` : Toggle source sidebar
        - `Esc` : Clear current input
        """)

    # Auto-focus script
    st.markdown(
        """
        <script>
            function focus_input() {
                const input = document.querySelector('.stChatInput input');
                if (input) input.focus();
            }
            document.addEventListener('keydown', (e) => {
                if (e.key === '/' && !e.ctrlKey && !e.altKey && !e.metaKey) {
                    e.preventDefault();
                    focus_input();
                }
            });
            focus_input();
        </script>
    """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    load_dotenv(Path(__file__).resolve().with_name(".env"))
    main()

import hashlib
import os
import re
import sys
from multiprocessing import Pool, cpu_count
from pathlib import Path
from threading import Lock
from typing import Any

from bs4 import BeautifulSoup
from tqdm import tqdm
import nltk
from dotenv import load_dotenv

from rag_config import get_optional_path
from vault_store import atomic_write_json, load_vault, merge_vault_entries


_PUNKT_LOAD_LOCK = Lock()


def _get_sentence_tokenizer() -> Any:
    """Load the explicitly provisioned Punkt tables without network access."""
    configured = get_optional_path("EASY_RAG_NLTK_DATA")
    if configured is None:
        raise RuntimeError(
            "EASY_RAG_NLTK_DATA must point to a local NLTK data directory "
            "containing tokenizers/punkt_tab/english."
        )
    if not configured.is_dir():
        raise RuntimeError(
            f"EASY_RAG_NLTK_DATA does not exist or is not a directory: {configured}. "
            "Provision tokenizers/punkt_tab/english there."
        )

    language_dir = (configured / "tokenizers" / "punkt_tab" / "english").resolve()
    if not language_dir.is_relative_to(configured) or not language_dir.is_dir():
        raise RuntimeError(
            f"EASY_RAG_NLTK_DATA={configured} must contain the unpacked "
            "tokenizers/punkt_tab/english directory."
        )

    try:
        from nltk.tokenize.punkt import PunktSentenceTokenizer, load_punkt_params

        corpus_path = str(language_dir)
        # NLTK checks its registered roots again when opening each model file.
        with _PUNKT_LOAD_LOCK:
            register = corpus_path not in nltk.data.path
            if register:
                nltk.data.path.append(corpus_path)
            try:
                params = load_punkt_params(nltk.data.FileSystemPathPointer(corpus_path))
            finally:
                if register:
                    nltk.data.path.remove(corpus_path)
        return PunktSentenceTokenizer(params)
    except (LookupError, OSError, ValueError) as error:
        raise RuntimeError(
            f"EASY_RAG_NLTK_DATA={configured} could not load punkt_tab/english. "
            "Verify that the corpus is complete."
        ) from error


def clean_text(text):
    cleaned_text = re.sub(r"[^\x00-\x7F]+", " ", text)
    return re.sub(r"\s+", " ", cleaned_text).strip() + " "


def extract_text_from_html(file_path):
    try:
        with open(file_path, "r", encoding="utf-8") as html_file:
            return clean_text(BeautifulSoup(html_file, "html.parser").get_text(separator=" ", strip=True))
    except Exception as error:
        print(f"Error processing file {file_path}: {error}")
        return ""


def generate_chunk_id(text):
    return hashlib.sha256(text.encode()).hexdigest()


def split_into_chunks(text, tokenizer=None):
    tokenizer = tokenizer or _get_sentence_tokenizer()
    chunks = []
    current_chunk = ""
    for sentence in tokenizer.tokenize(text.strip()):
        if len(current_chunk) + len(sentence) + 1 < 1000:
            current_chunk += (sentence + " ").strip()
        else:
            if current_chunk:
                chunks.append({"id": generate_chunk_id(current_chunk), "text": current_chunk.strip()})
            current_chunk = (sentence + " ").strip()
    if current_chunk:
        chunks.append({"id": generate_chunk_id(current_chunk), "text": current_chunk.strip()})
    return chunks


def convert_html_to_json(directory_path: str | os.PathLike[str], vault_path: str | os.PathLike[str] = "vault.json") -> None:
    source = Path(directory_path).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(
            f"EASY_RAG_VAULT_SOURCE_DIR points to a missing directory: {source}"
        )
    if not source.is_dir():
        raise NotADirectoryError(
            f"EASY_RAG_VAULT_SOURCE_DIR must be a directory: {source}"
        )

    # Validate the explicit local corpus before scanning so a missing asset is
    # reported even when the selected source currently has no HTML files.
    tokenizer = _get_sentence_tokenizer()
    existing_data = load_vault(vault_path)
    html_files = [
        Path(root) / file_name
        for root, _, files in os.walk(source)
        for file_name in files
        if file_name.lower().endswith((".htm", ".html", ".xhtml", ".shtml", ".dhtml"))
    ]
    if html_files:
        with Pool(min(cpu_count(), len(html_files))) as pool:
            all_texts = list(tqdm(pool.imap(extract_text_from_html, map(str, html_files)), total=len(html_files), desc="Processing HTML files"))
    else:
        print(
            f"No HTML files found under {source}; writing the existing vault unchanged.",
            file=sys.stderr,
        )
        all_texts = []
    new_data = []
    for file_path, text in zip(html_files, all_texts):
        if text:
            new_data.append({
                "file_name": os.path.normpath(str(file_path.resolve())),
                "modification_time": file_path.stat().st_mtime,
                "chunks": split_into_chunks(text, tokenizer),
                "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            })
    atomic_write_json(vault_path, merge_vault_entries(existing_data, new_data))
    print(f"Vault updated: {len(new_data)} new/updated entries written to {vault_path}.")


def main():
    configured_path = get_optional_path("EASY_RAG_VAULT_SOURCE_DIR")
    if configured_path is not None:
        if not configured_path.is_dir():
            raise FileNotFoundError(
                f"EASY_RAG_VAULT_SOURCE_DIR must point to an existing directory: {configured_path}"
            )
        directory_path = str(configured_path)
    else:
        # The chooser remains available only for this standalone CLI mode.
        try:
            from tkinter import Tk, filedialog
            root = Tk()
            root.withdraw()
            directory_path = filedialog.askdirectory()
        except Exception as error:
            raise RuntimeError(
                "Tk is unavailable in this environment; set "
                "EASY_RAG_VAULT_SOURCE_DIR to an existing HTML directory."
            ) from error
    if directory_path:
        convert_html_to_json(directory_path)
    # Preserve the standalone chooser's historical cancellation no-op.
    return 0


def _cli_main():
    try:
        load_dotenv(override=False)
        return main()
    except (FileNotFoundError, NotADirectoryError, RuntimeError, OSError, ValueError) as error:
        print(f"Vault build failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(_cli_main())

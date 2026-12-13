import os
import sys
import time
import logging
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from pathlib import Path

# Import the required functions
import ollama
import json
from dotenv import load_dotenv

from chroma_hybrid_retrieval import (
    ChromaAccessError, open_writer_collection, persistent_selection, watcher_chunks,
)
from rag_config import chroma_target, get_optional_path
from embedding_contract import DEFAULT_EMBEDDING_MODEL

RED = "\033[91m"
RESET_COLOR = "\033[0m"


vault_embeddings = []

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

# Dictionary to store the last modification time of files
file_mod_times = {}



"""TODO :  the file links are not working. it will switch to new chat when i click on the link of the file or open path."""
"""TODO :  the file links are not working. it will switch to new chat when i click on the link of the file or open path."""
"""TODO :  the file links are not working. it will switch to new chat when i click on the link of the file or open path."""


collection_name = "html_chunks_text_in_documents"  # Ensure the collection name matches
STORE_PATH = Path.cwd() / "chroma"


class FileChangeHandler(FileSystemEventHandler):
    def __init__(self, folder_path, output_json="temp_vault.json"):
        self.folder_path = folder_path
        self.output_json = output_json

        # Load existing data from temp_vault.json
        if os.path.exists(self.output_json) and os.path.getsize(self.output_json) > 0:
            with open(self.output_json, "r", encoding="utf-8") as f:
                try:
                    self.existing_data = json.load(f)
                except json.JSONDecodeError:
                    self.existing_data = []
        else:
            self.existing_data = []
        self._writer_collection = None

    def _get_writer_collection(self):
        """Cache a successful selection so failed opens remain retryable."""
        if self._writer_collection is None:
            store_path, selected_collection = chroma_target(STORE_PATH, collection_name)
            self._writer_collection = open_writer_collection(
                store_path, selected_collection, DEFAULT_EMBEDDING_MODEL,
            )
        return self._writer_collection

    def on_created(self, event):
        """Triggered when a new file is created."""
        if not event.is_directory and event.src_path.endswith(
            (".html", ".htm", ".xhtml", ".shtml", ".dhtml")
        ):
            logging.info(f"New file detected: {event.src_path}")
            self.process_file(event.src_path)

    def on_modified(self, event):
        """Triggered when an existing file is modified."""
        if not event.is_directory and event.src_path.endswith(
            (".html", ".htm", ".xhtml", ".shtml", ".dhtml")
        ):
            file_path = event.src_path
            current_mod_time = os.path.getmtime(file_path)
            if (
                file_path not in file_mod_times
                or file_mod_times[file_path] != current_mod_time
            ):
                logging.info(f"File modified: {file_path}")
                self.process_file(file_path)

    def process_file(self, file_path):
        """Process new or modified files."""
        try:
            if Path(file_path).suffix.lower() not in {".html", ".htm", ".xhtml", ".shtml", ".dhtml"}:
                return
            modification_time = os.path.getmtime(file_path)

            from Semantic_chunking import extract_text_from_html, generate_chunk_id, split_into_chunks

            # Extract text and create chunks
            text = extract_text_from_html(file_path)
            if not text:
                logging.warning(f"No text extracted from {file_path}. Skipping.")
                return

            chunks = split_into_chunks(text)

            # Remove duplicates while preserving order
            seen_ids = {}
            unique_chunks = []

            for chunk in chunks:
                chunk_id = generate_chunk_id(chunk["text"])
                if chunk_id not in seen_ids:
                    seen_ids[chunk_id] = True
                    unique_chunks.append(chunk)
                else:
                    logging.info(
                        f"Duplicate chunk detected and removed: {chunk_id[:8]}..."
                    )

            chunks = unique_chunks
            chunk_ids = list(seen_ids.keys())

            # Check which chunks are missing from the database
            if not chunk_ids:
                return
            selection = persistent_selection(self._get_writer_collection())
            missing_chunk_ids = set(watcher_chunks(selection, DEFAULT_EMBEDDING_MODEL, chunk_ids))

            if not missing_chunk_ids:
                logging.info(
                    f"All chunks already exist in database for file: {file_path}"
                )
                return

            # Filter chunks to only process missing ones
            new_chunks = [
                chunk
                for chunk in chunks
                if generate_chunk_id(chunk["text"]) in missing_chunk_ids
            ]

            # Generate embeddings only for new chunks
            embeddings = []
            processed_chunks = []

            from Generate_embeddings import check_gpu_temperature

            for chunk in new_chunks:
                response = ollama.embeddings(
                    model=DEFAULT_EMBEDDING_MODEL, prompt=chunk["text"]
                )

                # Check GPU temperature if available
                gpu_temp = check_gpu_temperature()
                if gpu_temp is not None and gpu_temp > 51:
                    print(
                        f"{RED}GPU temp is too high ({gpu_temp}°C). Pausing temporarily...{RESET_COLOR}\n"
                    )
                    time.sleep(30)

                if "embedding" in response:
                    embeddings.append(response["embedding"])
                    processed_chunks.append(chunk)
                else:
                    logging.warning(
                        f"Failed to get embedding for chunk: {chunk['text']}"
                    )

            # Add new chunks to ChromaDB
            if processed_chunks:
                ids = [generate_chunk_id(chunk["text"]) for chunk in processed_chunks]
                documents = [chunk["text"] for chunk in processed_chunks]
                metadatas = [
                    {
                        "file_name": file_path,
                        "modification_time": modification_time,
                    }
                    for chunk in processed_chunks
                ]
                added = set(watcher_chunks(
                    selection, DEFAULT_EMBEDDING_MODEL, ids,
                    dict(embeddings=embeddings, documents=documents, metadatas=metadatas),
                ))
                if not added:
                    return
                processed_chunks = [chunk for key, chunk in zip(ids, processed_chunks) if key in added]
                logging.info(f"Added {len(added)} new chunks to ChromaDB")

                # Update vault.json
                new_entry = {
                    "file_name": file_path,
                    "modification_time": modification_time,
                    "chunks": processed_chunks,
                }
                self._update_vault_json(new_entry)

        except ChromaAccessError as error:
            if self._writer_collection is not None and error.code in {"changed", "missing_store"}:
                logging.error("The watcher destination changed or is missing. Restore the original Chroma store "
                              "and retry, or restart the watcher to select the intended store.")
            else:
                logging.error("Chroma watcher could not process the file. %s", error)
        except Exception as e:
            logging.error(f"Error processing file {file_path}: {e}")

    def _update_vault_json(self, new_entry):
        """Helper method to update vault.json"""
        if not any(
            entry["file_name"] == new_entry["file_name"]
            and entry["modification_time"] == new_entry["modification_time"]
            for entry in self.existing_data
        ):
            self.existing_data.append(new_entry)
            file_mod_times[new_entry["file_name"]] = new_entry["modification_time"]
            with open(self.output_json, "w", encoding="utf-8") as f:
                json.dump(self.existing_data, f, indent=2)


def scan_initial_files(folder_path, handler):
    """Initial scan to detect and process all existing files."""
    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith((".html", ".htm", ".xhtml", ".shtml", ".dhtml")):
                file_path = os.path.join(root, file)
                handler.process_file(file_path)
    logging.info("Initial scan complete. Monitoring for changes...")


def monitor_folder(folder_path):
    """Set up initial indexing and watch for eligible changes."""
    selected_folder = Path(folder_path).expanduser().resolve()
    if not selected_folder.is_dir():
        raise FileNotFoundError(
            f"EASY_RAG_MONITOR_DIR must point to an existing directory: {selected_folder}"
        )
    logging.info(f"Starting to monitor folder: {folder_path}")
    handler = FileChangeHandler(str(selected_folder))
    scan_initial_files(str(selected_folder), handler)

    observer = Observer()
    observer.schedule(handler, str(selected_folder), recursive=True)
    observer.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
        logging.info("Monitoring stopped.")
    observer.join()


def main():
    load_dotenv(override=False)
    configured_folder = get_optional_path("EASY_RAG_MONITOR_DIR")
    if configured_folder is None:
        print(
            "EASY_RAG_MONITOR_DIR must be set to an existing directory before the watcher can scan.",
            file=sys.stderr,
        )
        return 2
    if not configured_folder.is_dir():
        print(
            f"EASY_RAG_MONITOR_DIR must point to an existing directory: {configured_folder}",
            file=sys.stderr,
        )
        return 2
    try:
        monitor_folder(configured_folder)
    except (FileNotFoundError, NotADirectoryError, OSError, ChromaAccessError) as error:
        print(f"Watcher failed: {error}", file=sys.stderr)
        return 2
    return 0


def cli(args):
    if not args:
        return main()
    if args in (["--live-sync"], ["--enroll-monitor"]):
        from live_monitor import main as live_main
        return live_main(enroll=args[0] == "--enroll-monitor")
    print("Expected --live-sync or --enroll-monitor, or no arguments for legacy HTML.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(cli(sys.argv[1:]))

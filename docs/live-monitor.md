# Add-only document monitor

Use this mode with a locally enrolled, backed-up Chroma collection and
the same local Ollama embedding model. It targets the repository's
`chroma` directory and the existing `html_chunks_text_in_documents`
collection. It never creates a collection. Keep the legacy watcher and
other writers stopped. Follow the repository security and enrollment
requirements before activation.

## Enable from PowerShell

Run these commands from the repository with the maintained ingestion
dependencies installed. Set an absolute local root. The batch launcher
defaults to the signed-in user's Google Drive directory if that variable
is absent. Only locally available files are eligible.

```powershell
$env:EASY_RAG_MONITOR_DIR = Join-Path $HOME 'Google Drive'
.\.venv\Scripts\python.exe -B monitor_file_changes_update_chromaDB.py --enroll-monitor
.\Monitor_changes_for_chromadb_groq_chat.bat
```

Enrollment is explicit and exclusive. The monitor pins the source root,
database file identity, collection UUID, model digest and dimension in
the user's local application state. A new target needs fresh verification
and enrollment. The original HTML-only Python entry point remains
available without flags. The batch file launches the new mode.

## Boundaries

- Polling covers both existing files and new or changed files after downtime.
  Only files stable for at least five seconds are considered. Fresh updates
  take priority during the backlog. The next pass reconciles missed work.
- Index TXT, Markdown, HTML variants and DOCX. Text inputs use UTF-8 or
  UTF-16 with a byte order mark. The raw bytes supply the source hash.
  Reject ambiguous encodings. Split new text at up to 450 characters to
  leave room for dense punctuation in the 512-token embedding window.
  Use the HTML editions of converted PDFs. Skip shortcuts, placeholders,
  links, caches, temporary
  files and credential-like names. The source limit is 16 MiB and extracted
  text is limited to 2 MiB. Limit each source to 1,024 new chunks.
  Filename filters cannot recognize every secret.
  Choose a root approved for local retrieval. Additional format adapters
  require independent parser and privacy tests.
- Reuse document SHA-256 IDs, including legacy HTML matching. The first
  source for identical text retains attribution. Add only missing chunks.
  Earlier versions and removed files remain searchable. This mode does
  not prune or overwrite managed ingestion rows. Do not combine it with
  managed sync on the same inputs.
- Embedding calls use the existing loopback-only digest check. Every write
  goes through the existing store lock and recovery fence. A partial add
  is retried by content ID. The monitor checkpoints a group only after
  verifying that its IDs exist. The separate managed sync recovery journal
  must be resolved through the documented recovery procedure.
- Enable only the original read-only MCP server for private local model
  sessions. Tool output is untrusted and may contain private excerpts.
  Keep the app, API and model local. The monitor does not change API
  permissions, CORS or provider credentials.

## Operations

State lives under `%LOCALAPPDATA%\easy-local-rag\monitor`. Inspect
`health.json` for PID, update time, eligible files, pending work, invalid
inputs, newly added chunks, record count and retry reason. Counts of
checked files and added chunks are per process. A second monitor exits
with 75. A missing enrollment or a changed target exits with 2.

Create an empty `stop` file there to request a graceful stop. Wait for
the monitor to finish its current group, then check the stopped status
and confirm process exit. Keep that file in place to inhibit restart.
Remove only that marker when resuming. Preserve the enrollment and
progress database. Restarting safely rechecks unfinished work. If the
store was restored from backup, also archive the monitor state and
re-enroll after verifying the store. Otherwise its file checkpoints
could describe a later database.

If the phase is `deferred`, check `invalid` and `reasons`. Empty, binary,
oversized or undecodable inputs keep their pending status. Editing a file
changes its size or modification time and triggers a new check. A process
restart also clears the temporary skip list. Unchanged files are identified
by relative path, byte size and modification time. Changes that preserve
both size and timestamp may be missed. Do not lower safeguards to clear a
pending count.

For Windows sign-in, use a per-user Task Scheduler entry at interactive
logon with limited privileges. Launch the absolute batch path from the
checkout, allow one instance and disable the execution time limit. Check
both the task's state and the last update of `health.json`. A running task
alone does not prove ingestion.

The monitor stores no document bodies in its progress files. Chroma,
the derived lexical index, backups and LM Studio conversations contain
private data. Keep them on the approved machine.

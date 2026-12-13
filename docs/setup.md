# Maintained setup

This guide is for the maintained local-Chroma slice of `easy-local-rag`. It is
tested against CPython 3.11 on Windows AMD64 and Ubuntu 24.04 x86_64. The
project is not packaged as an application wheel: the checkout is the
distribution, `pyproject.toml` declares dependencies, and `uv.lock` is the
single locked dependency input.

No install step below installs a model, reads a credential, or enrolls a
production provider. The optional vault section explicitly downloads one
immutable public `punkt_tab` asset only when that feature is chosen. Provider
generation is a separate, reviewed deployment decision; keep it disabled while
proving setup.

## 1. Checkout and prerequisites

```text
git clone --branch GUI-BM25-hyb-kkro-tkn-lmt-synms-mon-chngs-streamlit-chromadb-docs https://github.com/sriharshaguthikonda/easy-local-rag.git
cd easy-local-rag
```

The supported platform pairs are Windows on AMD64 and Ubuntu 24.04 on x86_64.
Other platforms may work but are outside this locked setup proof.

### Windows: isolated `uv` bootstrap

Install 64-bit CPython 3.11 from [Python.org](https://www.python.org/downloads/windows/)
and check `py -3.11 --version`. From the checkout root in PowerShell, install
`uv` into an isolated environment:

```powershell
py -3.11 -m venv .uv-bootstrap
.\.uv-bootstrap\Scripts\python.exe -m pip install --no-cache-dir uv==0.11.25
.\.uv-bootstrap\Scripts\uv.exe --version
.\.uv-bootstrap\Scripts\uv.exe sync --python 3.11 --locked --no-build
```

If a per-user Python install is already the site-package boundary, the
equivalent pinned bootstrap is `py -3.11 -m pip install --user --no-cache-dir uv==0.11.25`.
Do not use an unpinned `pip install uv`, `sudo pip`, or a system-wide Python
modification. The remainder of this guide abbreviates the selected executable
as `uv`; if it is not on `PATH`, use
`.\.uv-bootstrap\Scripts\uv.exe` in every command.

### Ubuntu: PEP 668-safe isolated bootstrap

The distro's default Python can stay in place. From the checkout root, use
the [versioned uv installer](https://docs.astral.sh/uv/getting-started/installation/)
and install a managed CPython 3.11 for this project:

```bash
mkdir -p .uv-bootstrap/bin
curl --fail --silent --show-error --location --output .uv-bootstrap/install.sh https://astral.sh/uv/0.11.25/install.sh
UV_UNMANAGED_INSTALL="$PWD/.uv-bootstrap/bin" sh .uv-bootstrap/install.sh
export UV_PYTHON_INSTALL_DIR="$PWD/.uv-bootstrap/python"
.uv-bootstrap/bin/uv --version
.uv-bootstrap/bin/uv python install 3.11 --no-bin
.uv-bootstrap/bin/uv sync --python 3.11 --managed-python --locked --no-build
```

Use `.uv-bootstrap/bin/uv` for the remaining commands and keep
`UV_PYTHON_INSTALL_DIR` set in the shell when syncing.

## 2. Select the dependency profile

The base project contains the guarded terminal clients and shared Chroma
runtime. Choose the optional surfaces you intend to run and combine their
`--extra` flags in the same sync command. Each line below is an example of a
separate selection:

```text
uv sync --python 3.11 --locked --no-build
uv sync --python 3.11 --locked --no-build --extra streamlit
uv sync --python 3.11 --locked --no-build --extra desktop
uv sync --python 3.11 --locked --no-build --extra ingest
```

The profiles are additive. `streamlit` supplies the Streamlit UI, `desktop`
supplies PyQt5 and the desktop search dependencies, and `ingest` supplies the
document parsers, splitter, watcher, vault, and CSV-ingest support. Use all three when
working across the complete maintained surface:

```text
uv sync --python 3.11 --locked --no-build --all-extras --group dev
```

`uv.lock` is authoritative. Do not revive the historical
`requirements.txt`/`requirements-dev.txt` files as setup inputs, and do not
run an unconstrained `pip install -r ...`. No cached package, model, dataset,
credential, Ollama server, Docker daemon, Torch installation, Milvus server,
PostgreSQL server, or hosted provider is needed for the offline walkthrough.

To prove a fresh network install rather than a local-cache hit, set
`UV_NO_CACHE=1` for the sync in a disposable environment:

```powershell
$env:UV_NO_CACHE = "1"
uv sync --python 3.11 --locked --no-build
```

```bash
UV_NO_CACHE=1 uv sync --python 3.11 --locked --no-build
```

For every command in the rest of this guide, use `uv run --no-sync`. The
`--no-sync` guard proves that the command is using the environment just
selected rather than silently changing it.

## 3. Local configuration and a no-credential smoke test

The canonical shared Chroma settings are:

| Variable | Meaning |
| --- | --- |
| `EASY_RAG_CHROMA_DIR` | Explicit directory containing the selected Chroma store. |
| `EASY_RAG_CHROMA_COLLECTION` | Exact collection name in that store. |
| `EASY_RAG_MONITOR_DIR` | Existing HTML folder for the watcher; it is required for headless runs. |
| `EASY_RAG_VAULT_SOURCE_DIR` | Existing HTML folder for the vault builder. |
| `EASY_RAG_NLTK_DATA` | Local NLTK data root containing `tokenizers/punkt_tab`. |
| `PYTHON_DOTENV_DISABLED` | Set to `1` for a credential-free verification process. |

Set `EASY_RAG_CHROMA_DIR` and `EASY_RAG_CHROMA_COLLECTION` together for every
writer and reader. The maintained callers preserve their historical empty-value
fallbacks: the guarded CLI/importer/watcher use the historical
`html_chunks_text_in_documents` lineage and checkout-relative `chroma` path,
while Streamlit uses `html_chunks_temp` and its historical `./chroma` path. An
explicit pair avoids accidentally crossing those lineages. The Qt client also
keeps an explicit directory chooser and saved selection; environment variables
do not replace its **Connect** action. For clients that load `.env`, values
already present in the process environment are the intended source of truth for
this walkthrough.

For a no-live-credentials test, start a fresh shell and clear provider
variables. These commands do not contact a provider:

```powershell
$env:PYTHON_DOTENV_DISABLED = "1"
$env:GROQ_API_KEY = ""
$env:OLLAMA_HOST = ""
$env:EASY_RAG_GENERATION_PROFILES = ""
$env:EASY_RAG_CHROMA_DIR = (Join-Path $PWD ".scratch\onboarding-chroma")
$env:EASY_RAG_CHROMA_COLLECTION = "onboarding_docs"
New-Item -ItemType Directory -Force (Split-Path $env:EASY_RAG_CHROMA_DIR) | Out-Null
```

```bash
export PYTHON_DOTENV_DISABLED=1
unset GROQ_API_KEY OLLAMA_HOST EASY_RAG_GENERATION_PROFILES
export EASY_RAG_CHROMA_DIR="$PWD/.scratch/onboarding-chroma"
export EASY_RAG_CHROMA_COLLECTION=onboarding_docs
mkdir -p "$(dirname "$EASY_RAG_CHROMA_DIR")"
```

The offline commands below use local Chroma and lexical retrieval only. If a
test shell has a network-denial harness, keep DNS and external destinations
blocked; local subprocess IPC and a disposable loopback peer are sufficient.
Do not enroll `config/generation-models.json` for this check: it is policy
metadata until a deployment-specific tokenizer, template, revision, and
capacity receipt satisfy the [request-admission policy](request-admission.md).

## 4. Exact synthetic CSV, provenance, and both guarded terminals

Install the importer alongside the base terminal clients before starting:

```text
uv sync --python 3.11 --locked --no-build --extra ingest
```

The importer accepts the five-column vector export format and requires a
sidecar named `<csv>.provenance.json`. This fixture uses the maintained
`mxbai-embed-large` embedding stamp, three dimensions, and a SHA-256 digest of
the exact CSV bytes. It is disposable and contains no user data.

### Windows PowerShell

```powershell
@'
import csv, hashlib, json
from pathlib import Path

p = Path('.scratch/onboarding.csv')
p.parent.mkdir(parents=True, exist_ok=True)
with p.open('w', encoding='utf-8', newline='') as handle:
    writer = csv.writer(handle)
    writer.writerow(['id', 'text', 'file_name', 'modification_time', 'embedding'])
    writer.writerow(['fixture', 'onboarding lighthouse', 'synthetic.html', 1, '[1,0,0]'])
provenance = {
    'schema_version': 1,
    'embedding_model': 'mxbai-embed-large',
    'dimensions': 3,
    'csv_sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
}
p.with_name(p.name + '.provenance.json').write_text(
    json.dumps(provenance, sort_keys=True) + '\n', encoding='utf-8'
)
print(p)
print(provenance['csv_sha256'])
'@ | uv run --no-sync python -

uv run --no-sync python Text_embeddings_to_chromadb_python.py .scratch/onboarding.csv
uv run --no-sync python groq_lama_chromadb_RAG_ETTS.py --offline-search "onboarding lighthouse"
uv run --no-sync python streamlit_groq_lama_chromadb_RAG_ETTS.py --offline-search "onboarding lighthouse"
```

### Ubuntu

```bash
uv run --no-sync python - <<'PY'
import csv, hashlib, json
from pathlib import Path

p = Path('.scratch/onboarding.csv')
p.parent.mkdir(parents=True, exist_ok=True)
with p.open('w', encoding='utf-8', newline='') as handle:
    writer = csv.writer(handle)
    writer.writerow(['id', 'text', 'file_name', 'modification_time', 'embedding'])
    writer.writerow(['fixture', 'onboarding lighthouse', 'synthetic.html', 1, '[1,0,0]'])
provenance = {
    'schema_version': 1,
    'embedding_model': 'mxbai-embed-large',
    'dimensions': 3,
    'csv_sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
}
p.with_name(p.name + '.provenance.json').write_text(
    json.dumps(provenance, sort_keys=True) + '\n', encoding='utf-8'
)
print(p)
print(provenance['csv_sha256'])
PY

uv run --no-sync python Text_embeddings_to_chromadb_python.py .scratch/onboarding.csv
uv run --no-sync python groq_lama_chromadb_RAG_ETTS.py --offline-search "onboarding lighthouse"
uv run --no-sync python streamlit_groq_lama_chromadb_RAG_ETTS.py --offline-search "onboarding lighthouse"
```

Both terminal results should contain `onboarding lighthouse` and
`synthetic.html`. A missing CSV or mismatched sidecar must fail before creating
the configured store. The importer and both terminals must use the same
explicit directory and collection; no `./chroma` fallback should be created by
this walkthrough.

## 5. PyQt and Streamlit queries

Install the relevant profile first:

```text
uv sync --python 3.11 --locked --no-build --extra desktop
uv sync --python 3.11 --locked --no-build --extra streamlit
```

### PyQt desktop

```text
uv run --no-sync python rag_gui.py
```

In **ChromaDB**, enter or browse to the same `EASY_RAG_CHROMA_DIR` directory
(the directory containing `chroma.sqlite3`), enter `onboarding_docs`, click
**Connect**, type `onboarding lighthouse`, and click
**Search Only**. Do not click **Send** for this provider-free check. The Qt
client preserves explicit selection and will not silently migrate or create an
unselected store.

On Ubuntu 24.04, install the system libraries used by the PyQt5 wheel from
the [Ubuntu Qt 5 runtime dependencies](https://packages.ubuntu.com/noble/libqt5gui5t64):

```bash
sudo apt-get update
sudo apt-get install --no-install-recommends \
  libegl1 libgl1 libglib2.0-0t64 libfontconfig1 libfreetype6 libdbus-1-3 \
  libx11-6 libx11-xcb1 libxext6 libxcb1 libxcb-icccm4 libxcb-image0 \
  libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 libxcb-render0 libxcb-shape0 \
  libxcb-shm0 libxcb-sync1 libxcb-util1 libxcb-xfixes0 libxcb-xinerama0 \
  libxcb-xkb1 libxkbcommon0 libxkbcommon-x11-0
```

Run the desktop client in an X11 session or under XWayland. The application
also runs in CI using the Qt offscreen and virtual X11 display backends.

### Streamlit

```text
uv run --no-sync streamlit run streamlit_app.py
```

The checked-in Streamlit configuration binds to `127.0.0.1` and disables usage
statistics. Open the local URL, leave the provider/mode selector at **Offline
search**, enter `onboarding lighthouse`, and submit it. A clean session starts
in Offline search so setup does not look up a Groq catalogue; deliberately
choosing Groq or Ollama is a separate provider action and retains that choice
for the session. The result should cite `synthetic.html` and contain the marker.

The Streamlit backend's `--offline-search` terminal remains useful for a
headless check; the browser flow proves the local UI path. Local speech is an
optional system capability (Microsoft desktop voice on Windows, `espeak` or
`espeak-ng` on Linux); it is not required for offline retrieval.

### Optional generation and audio

Use the [request-admission policy](request-admission.md) to configure an
explicitly reviewed deployment. Groq can receive the query and retrieved
evidence for answer generation. For local generation, use the separately
configured Ollama or LM Studio deployment and the matching embedding model.
The guarded offline commands perform lexical search without any of these
services.

The terminal flag `--allow-cloud-speech` allows gTTS to send accepted answer
text to Google's speech service. MP3 decoding and playback need FFmpeg on
`PATH`. Keep the flag off for local-only use. Streamlit **Enable local speech**
uses the installed system voice and plays the latest accepted answer through
the browser. Launch from the checkout so the audio cache guard loads.

The maintained commands take typed input. The older wake-word helper is
outside the supported setup. It would require a microphone, PyAudio, and
network access to Google speech recognition.

## Deterministic document sync

Install the ingest profile with `uv sync --python 3.11 --locked --no-build --extra ingest`.
Use an existing Chroma collection labelled for the selected model and an
installed Ollama embedding model served on `127.0.0.1:11434`. The model and
vector dimensions must match the collection. The first command parses files
offline. Dry run reads the target and reports planned counts without sending
text to Ollama.

```text
uv run --no-sync python chroma_ingest.py scan ./documents
uv run --no-sync python chroma_ingest.py sync ./documents --store ./.scratch/writer-chroma --collection my_docs --embedding-model mxbai-embed-large --dry-run
uv run --no-sync python chroma_ingest.py sync ./documents --store ./.scratch/writer-chroma --collection my_docs --embedding-model mxbai-embed-large
```

Use `--include` or `--exclude` more than once to apply globs to paths relative
to the root, with `/` as the separator. Exclusions take precedence. The tool
supports UTF-8 text and Markdown, HTML, text PDFs, and DOCX body paragraphs
and tables. Prepare OCR and protected PDFs separately. Each source is limited
to 16 MiB of input, 2 MiB of normalized text, and 1,024 chunks. Use the same physical root on subsequent runs.
Identical content at two paths retains two independent sources. A uniquely
matching move can retain its vectors, and an unchanged file is skipped.
If an owned source loses some chunks, a subsequent sync of the available
source restores its deterministic chunk set.

Missing sources are retained by default. With `--prune`, a complete scan can
remove chunks this command owns for missing, in-scope sources. Changed
sources can also replace their previously owned chunks. The native worker
checks source identity or absence again immediately before recording a write.
Back up the store before enabling either workflow on an important corpus. Existing CSV and
watcher rows can coexist, so ingesting a file already represented in those
rows can surface duplicate evidence. Prefer a separate collection when
evaluating the new workflow with an existing corpus.

The command reports counts and a static error code on failure. A failed
source keeps its earlier chunks. If an interruption leaves a pending update,
maintained readers and writers stop for that store until recovery:

```text
uv run --no-sync python chroma_ingest.py recover --store ./.scratch/writer-chroma
```

Run recovery with the same account and application-state directory. It uses a
private SQLite record containing the pending source text and vectors and needs
only the original Chroma store and collection. Keep the state directory local
and private. Recover before switching versions or restoring a store backup.
If the collection was replaced while an operation was pending, recovery refuses
the replacement and keeps the store fenced. Replay requires the original
collection and database file identity, which a copied backup may not preserve.
The next search follows the [lexical index](lexical-index.md)'s normal refresh
path. Use the existing restore procedure if a backup replaces the native store.
Application fencing coordinates the maintained tools using the same
application state. Schedule other native Chroma clients separately.

## 6. HTML watcher

For continuous add-only HTML, text, Markdown and DOCX indexing into the
explicitly enrolled original collection, follow the [live monitor guide](live-monitor.md).
The Windows monitor batch file uses that mode. The no-argument Python
examples below run the legacy HTML watcher against a scratch store.

The watcher is a writer. Give it an existing directory, a Chroma destination,
and a local Ollama server serving `mxbai-embed-large`. The watcher submits HTML
chunks to that server. Set `OLLAMA_HOST` to the intended loopback endpoint
before running it. Use a different Chroma directory from the three-dimensional
synthetic CSV. A real embedding model has its own output dimensions.

Install its profile with `uv sync --python 3.11 --locked --no-build --extra ingest`.
For a credential- and model-free watcher check, install the same extra with
`--group dev` and run:

```text
uv run --no-sync python -m pytest tests/test_install_onboarding.py -q -k watcher
```

With a local embedding server ready, use a separate scratch store and source:

```powershell
$env:OLLAMA_HOST = 'http://127.0.0.1:11434'
$env:EASY_RAG_CHROMA_DIR = Join-Path $PWD '.scratch\watch-chroma'
$env:EASY_RAG_CHROMA_COLLECTION = 'watcher_docs'
New-Item -ItemType Directory -Force .scratch\watch | Out-Null
Set-Content -Encoding utf8 .scratch\watch\synthetic.html '<html><body>watchtower onboarding</body></html>'
$env:EASY_RAG_MONITOR_DIR = (Resolve-Path .scratch\watch).Path
uv run --no-sync python monitor_file_changes_update_chromaDB.py
```

```bash
export OLLAMA_HOST=http://127.0.0.1:11434
export EASY_RAG_CHROMA_DIR="$PWD/.scratch/watch-chroma"
export EASY_RAG_CHROMA_COLLECTION=watcher_docs
mkdir -p .scratch/watch
printf '%s\n' '<html><body>watchtower onboarding</body></html>' > .scratch/watch/synthetic.html
export EASY_RAG_MONITOR_DIR="$PWD/.scratch/watch"
uv run --no-sync python monitor_file_changes_update_chromaDB.py
```

Stop the foreground watcher after the initial scan with Ctrl+C, then query the
same explicit Chroma directory/collection using either guarded terminal. A
missing or non-directory `EASY_RAG_MONITOR_DIR` must fail before a scan or
write. The maintained semantic splitter does not need Torch, Tk, or a runtime
NLTK download.

## 7. Standalone HTML vault

The vault builder is separate from Chroma. Install its profile with
`uv sync --python 3.11 --locked --no-build --extra ingest`. Set an existing
source directory and prepare `punkt_tab` yourself. The builder reads the asset
locally when it runs. The pinned public asset is:

```text
https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/tokenizers/punkt_tab.zip
SHA256 e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106
```

Use the pinned archive only after its SHA-256 matches.

Download and verify that exact URL, then unpack it under
`<asset dir>/tokenizers`; the resulting path must include
`<asset dir>/tokenizers/punkt_tab`. For example, with an explicit asset root:

```powershell
New-Item -ItemType Directory -Force .scratch\vault-source | Out-Null
'<html><body><p>Synthetic onboarding example. The vault builder reads this sentence.</p></body></html>' |
  Set-Content -Encoding utf8 .scratch\vault-source\example.html
$asset = Join-Path (Resolve-Path .scratch).Path 'nltk-data'
New-Item -ItemType Directory -Force "$asset\tokenizers" | Out-Null
$zip = "$asset\punkt_tab.zip"
Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/tokenizers/punkt_tab.zip' -OutFile $zip
if ((Get-FileHash $zip -Algorithm SHA256).Hash.ToLower() -ne 'e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106') { throw 'punkt_tab SHA-256 mismatch' }
Expand-Archive -Path $zip -DestinationPath "$asset\tokenizers" -Force
$env:EASY_RAG_NLTK_DATA = $asset
$env:EASY_RAG_VAULT_SOURCE_DIR = (Resolve-Path .scratch\vault-source).Path
uv run --no-sync python Vault_json_creation_from_HTMLs.py
```

On Ubuntu, use the same immutable URL with `curl --fail --location`, verify it
with `sha256sum`, and extract into `$asset/tokenizers`:

```bash
asset="$PWD/.scratch/nltk-data"
mkdir -p "$asset/tokenizers" .scratch/vault-source
printf '%s\n' '<html><body><p>Synthetic onboarding example. The vault builder reads this sentence.</p></body></html>' > .scratch/vault-source/example.html
curl --fail --location --output "$asset/punkt_tab.zip" 'https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/tokenizers/punkt_tab.zip' || exit 1
printf '%s  %s\n' 'e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106' "$asset/punkt_tab.zip" | sha256sum --check || exit 1
uv run --no-sync python -m zipfile -e "$asset/punkt_tab.zip" "$asset/tokenizers" || exit 1
export EASY_RAG_NLTK_DATA="$PWD/.scratch/nltk-data"
export EASY_RAG_VAULT_SOURCE_DIR="$PWD/.scratch/vault-source"
uv run --no-sync python Vault_json_creation_from_HTMLs.py
```

The builder writes `vault.json` in the checkout's current directory. Keep that
generated file and the asset directory outside commits. A missing or invalid
explicit source path reports an error before writing. An existing source
directory without HTML leaves the vault entries as they were. For headless
use, set the source explicitly before launching.

## 8. Optional LM Studio runtime

`lmstudio_runtime/` is a separate Node 22 project with its own
`package-lock.json`; it is not part of Python `uv sync`:

```text
cd lmstudio_runtime
node --version
npm ci --ignore-scripts
```

The maintained proof path is Windows-only, uses a synthetic loopback peer, and
does not load or configure a real model. Follow
[lmstudio_runtime/README.md](../lmstudio_runtime/README.md) for its pinned
wire tests. A real deployment remains unenrolled until the matching
[request-admission evidence](request-admission.md) exists.

## 9. Verification and cleanup

For the full contributor suite, install all extras and the separate `dev` group first:

```text
uv sync --python 3.11 --locked --no-build --all-extras --group dev
uv pip check
uv run --no-sync python -m pytest tests -q
uv run --no-sync python -m py_compile rag_gui.py GUI_direct_search.py streamlit_app.py groq_lama_chromadb_RAG_ETTS.py streamlit_groq_lama_chromadb_RAG_ETTS.py Text_embeddings_to_chromadb_python.py monitor_file_changes_update_chromaDB.py Vault_json_creation_from_HTMLs.py
```

The full suite may include platform-specific GUI/provider tests; report those
limits rather than enabling credentials or a real model to make them pass.
Keep `.scratch`, `.uv-bootstrap`, `.venv`, Chroma stores, vault output, package
caches, and receipts containing machine paths outside the Git tree. Confirm
before publishing:

```text
git check-ignore .env .env.local .venv/
```

Never add credentials to this repository. The historical key exposure remains
the separate [#2 rotation/history gate](issues/ISSUE-002-rotate-groq-keys.md).

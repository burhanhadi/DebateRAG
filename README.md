# DebateRAG

**Adversarial Multi-Agent Debate for Grounded Claim Verification and Policy Analysis**

CS5004 Advanced Generative AI · FAST-NUCES Lahore

DebateRAG checks a claim against a selected contract. The research question is whether debate over retrieved evidence improves verdict accuracy and reduces unsupported assertions. The project will compare zero-shot inference, single-agent RAG, and a Retriever–Pro–Con–Judge workflow on the same reviewed benchmark.

## Classroom demo

[Open DebateRAG on GitHub Pages](https://burhanhadi.github.io/DebateRAG/)

- Open **Architecture → Replay two rounds → Debate**, then expand the second round to see each agent’s argument and the judge’s assessment.
- In **Verification Lab**, choose a recorded benchmark case to replay its verdict and inspect its citations. Open **Benchmark** to compare the three methods across the 40 test claims.

The hosted demo works without a GitHub login or API key. To verify a new claim with OpenRouter, run the local app below.

## Start the showcase

Open [DebateRAG-Showcase.html](DebateRAG-Showcase.html) from your local copy in Chrome. It works offline with the original benchmark runs, source contracts, and no API key. In **Verification Lab**, pick a benchmark example and click **Replay debate**. Open **Debate** for the transcript or click a citation to see the source. For a recorded two-round run, open **Architecture → Replay two rounds**.

To serve the same interface from your local checkout, run the following from the project root with Python 3.13 or newer.

```bash
python3 -m src.demo
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). If the port is in use, pass `--port 8001`. The local server supports recorded replay with Python alone. Use Python 3.13 for the full environment and install the dependencies to enable the Streamlit entry point and live runs.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

To regenerate the standalone replay after editing the frontend, run `python3 -m src.demo --export DebateRAG-Showcase.html`.

## Run from the project folder

The bundled contracts and SQLite index let this checkout run keyword retrieval with Python alone. For live generation, copy `.env.example` to `.env` and set `OPENROUTER_API_KEY`. Keep `.env` private. The default model and the model used in the recorded benchmark is GPT-5.4 mini (`openai/gpt-5.4-mini`), a paid OpenRouter model with structured outputs. [Authentication](https://openrouter.ai/docs/api_reference/authentication) · [Model and pricing](https://openrouter.ai/openai/gpt-5.4-mini)

```bash
.venv/bin/python -m src.phase2 probe
.venv/bin/python -m src.phase2 search nda004 'New York City Department of Health' --query 'Mental Hygiene' --top-k 3
.venv/bin/python -m src.phase2 ask nda004 'Which organization is named in the agreement heading?'
```

`probe` sends a synthetic structured request and reports the model that generated it. `search` runs locally. `ask` sends the question and the selected passages to OpenRouter, then checks that its citation IDs belong to those passages. For a 401, check the API key. For a 402, check the OpenRouter balance and API key spending limit. For a 404, check that the configured model offers a structured-output endpoint. [Structured outputs](https://openrouter.ai/docs/guides/features/structured-outputs) · [API errors](https://openrouter.ai/docs/api/reference/errors-and-debugging)

## Phase 1. Setup and corpus verification

Use Python 3.13 for a fresh environment. The existing `data/raw/` and inventory are sufficient to build the index. If those texts need restoring, put the original `contract-nli.zip` in the project root and run `.venv/bin/python scripts/validate_dataset.py --write` after creating the environment.

```bash
python3.13 -m venv .venv
.venv/bin/python -m src.phase2 build
.venv/bin/python scripts/smoke_environment.py --offline
```

The validator checks all 40 mapped contracts against the archive when it is present. The smoke check can also verify the restored text hashes and inventory directly. The subset has 17 original hypotheses per contract and 680 annotations. `data/metadata/documents.json` records the mapping, provenance, and hashes.

## Phase 2. Retrieval and full verification

SQLite keyword search is the default. It indexes 523 passages over the 40 contracts and filters by contract ID before returning results. Ask and search accept additional `--query` terms and a `--top-k` limit. MiniLM/Chroma uses the same contract scope with cosine similarity and a separate index. Embedding inputs use a pinned tokenizer revision and an input limit check.

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/smoke_environment.py
.venv/bin/python -m src.phase2 search --backend semantic nda004 'New York City Department of Health' --top-k 3
```

The full verification command checks the archive, rebuilds the keyword and semantic indexes over all 40 contracts, tests document-scoped retrieval, invokes a minimal LangGraph graph, and verifies a live OpenRouter structured completion. It continues through independent checks so that each failure is reported separately. The first semantic build downloads the pinned embedding model. [Pinned MiniLM model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/c9745ed1d9f207416be6d2e6f8de32d1f16199bf)

Passages and index statistics are exported to `data/processed/`. Persistent indexes are under `vector_store/`. [Project status](PROJECT_STATUS.md) records the observed results and remaining verification.

## Phase 3. Benchmark and baselines

The frozen benchmark has 48 project-authored claims grounded in the restored contracts. Development uses eight claims across eight agreements. Test uses 40 claims across 32 other agreements. Confirmed agreement text is **Supported**, wording opposed by the text is **Refuted**, qualified applicability is **Conditional**, and an unestablished claim is **Insufficient Information**. The test distribution is 10, 10, 12 and 8, respectively. Gold evidence spans are checked against the original text. Independent label review remains pending.

```bash
.venv/bin/python -m src.evaluate validate
.venv/bin/python -m src.evaluate verify --method zero-shot nda033 'Manitoba Housing can demand that confidential information be returned.'
.venv/bin/python -m src.evaluate verify --method rag nda033 'Manitoba Housing can demand that confidential information be returned.'
.venv/bin/python -m src.evaluate run --method rag --split development --limit 1 --output results/rag-dev.jsonl
```

`zero-shot` receives the claim and document identity. `rag` also receives top-k passages from the target contract. Gold labels, rationales and source offsets stay outside both prompts. `run` writes each prediction or execution failure to JSONL. Use a new output path for each run.

## Phase 4. Debate graph

```mermaid
flowchart TD
    R[Retriever] --> P[Pro]
    P --> C[Con]
    C --> J[Judge]
    J --> Q{"Round remaining and evidence available?"}
    Q -->|Yes| P
    Q -->|No| V[Verdict and transcript]
```

The Retriever proposes targeted queries and fetches scoped evidence. Pro identifies support, Con tests qualifications and contradictions, and the Judge receives both arguments alongside the original passages. The graph bounds debate to one or two rounds. Each argument and verdict is checked against the retrieved citation IDs.

```bash
.venv/bin/python -m src.evaluate graph
.venv/bin/python -m src.evaluate verify --method debate --rounds 2 nda033 'Manitoba Housing can demand that confidential information be returned.'
```

The graph command emits the compiled LangGraph Mermaid definition when LangGraph is installed. The node tests exercise both round counts using deterministic replies. [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)

## Phase 5. Frozen evaluation

The primary run uses GPT-5.4 mini, SQLite keyword retrieval at k=5, and one debate round. It attempts 40 test claims for each of zero-shot, single-agent RAG, and DebateRAG, and records the outputs, retrieved evidence, debates, latency, provider token counts, and costs. The run config records hashes for the benchmark, retrieval snapshot, and source files. Repeating the command with the same frozen inputs resumes pending and failed cases. Use a new output directory to preserve the original result when checking a change.

```bash
.venv/bin/python -m src.experiments results/new-run --workers 8
.venv/bin/python -m src.audit results/new-run --workers 8
.venv/bin/python -m src.ablation results/new-run --workers 8
.venv/bin/python -m src.analyze results/new-run
```

The archived run is in `results/phase5-6/`. Its 120 records include 119 valid predictions and one zero-shot failure caused by an unexpected citation. Automated review graded every claim with one or more valid outputs. Method labels were hidden from the auditor, which used the same model as the candidates. `human_audit.csv` contains 10 stratified claims presented as 30 anonymous outputs. For independent review, fill the human verdict, citation faithfulness, assertion counts, and reviewer in the sheet, then rerun `src.analyze`. Keep `human_audit_key.json` aside until review is complete.

## Phase 6. Results and error analysis

| Architecture | Accuracy | Macro-F1 | Conditional accuracy | Unsupported assertions |
|---|---:|---:|---:|---:|
| Zero-shot | 55.0% | 0.519 | 8.3% | 53.6% |
| Single-agent RAG | 55.0% | 0.449 | 8.3% | 12.8% |
| DebateRAG | 67.5% | 0.677 | 33.3% | 16.0% |

DebateRAG gained 12.5 percentage points of accuracy relative to RAG. The paired 95% contract-bootstrap interval includes zero. In the exploratory comparison, giving single-agent RAG the exact DebateRAG passages yielded 55.0% accuracy. Automated citation faithfulness was 95.0% for DebateRAG and 82.5% for RAG. The unsupported-assertion measure comes from model grading. Spot checks in `review_notes.txt` flag inconsistent audit findings for the human reviewer.

See `results/phase5-6/analysis.txt` for cases and limitations, `metrics.json` for the full metrics, and the PNGs for performance, confusion, grounding, and efficiency figures. `development-two-round.json` records a separate live LangGraph smoke test. The primary metrics use one round. A full one-versus-two-round comparison remains optional.

The MiniLM/Chroma build and a scoped semantic query also passed. The primary run uses the frozen keyword index. A SOCKS-proxied environment may require installing `socksio` for the first MiniLM model download.

## Phase 7. Frontend and demo

| View | What to demonstrate |
|---|---|
| Verification Lab | Replay the adviser exception. The Judge returns **Conditional** and single-agent RAG returns **Supported**. Open the Debate tab, select a citation, and inspect the highlighted passage in the source contract. Try the other examples to show each available verdict. |
| Benchmark | Compare all three methods using verdict accuracy, grounding, latency, cost and per-class results. Search the 40 frozen claims and replay any case. The claim explorer preserves the archived single zero-shot failure, and the analysis explains the uncertainty in the measured accuracy gain. |
| Architecture | Explore Retriever, Pro, Con and Judge. The two-round example is a separate development smoke run. |
| Contract Library | Search and read all 40 agreements backing the retrieved passages. |

To verify a new claim, select **Live run**, enter a claim, and choose its contract and verification method. DebateRAG supports one or two rounds. You can also select **Compare all three methods**, which returns outputs as each method finishes. Live runs use the local `.env` configuration with OpenRouter, and provider charges apply. The course brief specifies free resources. Confirm whether using the recorded paid-model results is acceptable for submission.

Keyword retrieval uses the bundled SQLite index. Semantic retrieval uses the bundled semantic index and Chroma store, and it needs the pinned MiniLM model available to Sentence Transformers. The first load on a fresh computer may need internet access.

### Backup recording plan

Capture 60–90 seconds from the standalone showcase. Start with the adviser exception and show the Conditional verdict, then open the Con argument and its citation. Show the exact highlighted text in the contract. Open Compare to show the single-agent result, then switch to Benchmark and explain the 67.5% versus 55.0% accuracy and the confidence interval. Keep the standalone HTML alongside the recording for interactive questions.

## Scope and attribution

Independent benchmark and human audit review remain pending.

Yuta Koreeda and Christopher D. Manning. *ContractNLI: A Dataset for Document-level Natural Language Inference for Contracts*. Findings of EMNLP 2021. The archive includes the CC BY 4.0 licence and terms. [Paper](https://aclanthology.org/2021.findings-emnlp.164/) · [Dataset documentation](https://stanfordnlp.github.io/contract-nli/)

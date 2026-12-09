# DebateRAG project status

| Check | Observed result |
|---|---|
| Phase 1 architecture and corpus | Four-agent design defined. The archive and 680 original annotations were verified before the archive became unavailable in the project folder. The latest smoke check verified all 40 restored text hashes and the inventory. |
| Phase 1 runtime | Python 3.13.9, the paid OpenRouter probe, and compiled LangGraph are verified. |
| Phase 2 keyword retrieval | Built a persistent index of 523 passages. Verified original offsets, scoped top-k and multi-query search, and stable rebuilds. |
| Phase 2 semantic retrieval | Built a 470-passage MiniLM/Chroma index over all 40 contracts and verified a live scoped query. |
| Phase 3 benchmark | Froze 40 test claims and eight development claims over disjoint contracts. Verified class counts and 39 exact source spans. Independent team review remains pending. |
| Phase 3 baselines | Both generated structured verdicts live through GPT-5.4 mini. The RAG check returned Supported for the Manitoba Housing return-on-demand claim and cited passages in `nda033`. |
| Phase 4 debate | Compiled LangGraph passed the integration test and live one- and two-round runs. The two-round development check returned a cited Supported verdict. |
| LLM integration | OpenRouter is the sole backend. The previous model returned a 404 because its free route was retired. GPT-5.4 mini is now the fixed paid model. Authentication and live structured generation passed. |
| Phase 5 | Ran 120 architecture–claim pairs on the frozen benchmark using the compiled graph. Preserved one zero-shot citation validation failure. Automated audit covered all 40 claims. Independent review is pending for the 10-claim human audit. |
| Phase 6 | Generated metric tables, three figures, and failure analysis. DebateRAG reached 67.5% accuracy versus 55.0% for both baselines. The paired interval includes zero. The evidence-matched RAG comparison reached 55.0%. |
| Phase 7 | Implemented the verification lab, benchmark dashboard, architecture explorer, and 40-contract library. Added Streamlit and direct launch commands. The standalone replay embeds all 120 frozen outputs and the separate two-round development run. The README includes demo scenarios and a backup recording plan. |
| Tests | All 28 automated tests passed, including the replay data, source offsets, static export, and a two-round live stream with deterministic model replies. The showcase navigation, citation highlight, filters, and streamed result also passed DOM interaction checks. |

The [README](README.md) contains run commands and results. The Phase 7 environment blocked local browser preview and a fresh OpenRouter request. Independent benchmark and human audit review remain pending. Instructor approval for the domain adaptation and paid-model use remains unverified.

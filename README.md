# MLOPS_lab7


I extended the original RAG implementation by adding `mxbai-embed-large` and comparing it with `nomic-embed-text` using the same 976 document chunks and Qwen 2.5 3B generation model.

### Added Files
- `src/ingest_mxbai.py`: Generates and stores Mixedbread embeddings.
- `app/main_mxbai.py`: Implements RAG using Mixedbread.
- `db_mxbai/`: Stores the new embeddings.


### Embedding Model Comparison

Both embedding models were tested using the same dataset, questions, and generation model to compare their retrieval performance and answer quality.

| Parameter | Nomic | Mixedbread |
|---|---|---|
| Embedding model | `nomic-embed-text` | `mxbai-embed-large` |
| Embedding dimensions | 768 | 1024 |
| Document chunks | 976 | 976 |
| Top-K retrieval | 3 | 3 |
| Generation model | `qwen2.5:3b` | `qwen2.5:3b` |
| Port | 8001 | 8002 |
| Observed response time | Similar | Similar |
| Preliminary answer accuracy | Higher | Lower |

![Two Embedding Methods](https://github.com/user-attachments/assets/c2e33d69-6787-44e2-81de-7c94323fa475)

### Conclusion

Both embedding models showed similar observed response times. Nomic provided more relevant and detailed answers to the tested question, while Mixedbread demonstrated more cautious behavior when the retrieved context was insufficient. The preliminary results suggest that a larger embedding model and higher embedding dimensions do not necessarily guarantee better retrieval or answer quality.

# MLOPS_lab7

I extended the original RAG implementation by adding `mxbai-embed-large` and comparing it with `nomic-embed-text` using the same 976 document chunks and Qwen 2.5 3B generation model.

### Added Files
- `src/ingest_mxbai.py`: Generates and stores Mixedbread embeddings.
- `app/main_mxbai.py`: Implements RAG using Mixedbread.
- `db_mxbai/`: Stores the new embeddings.

### Embedding Model Comparison

Both embedding models were tested using the same dataset, question, and generation model to compare their retrieval performance and answer quality.

| Parameter | Nomic | Mixedbread |
|---|---|---|
| Embedding model | `nomic-embed-text` | `mxbai-embed-large` |
| Embedding dimensions | 768 | 1024 |
| Document chunks | 976 | 976 |
| Top-K retrieval | 3 | 3 |
| Generation model | `qwen2.5:3b` | `qwen2.5:3b` |
| Port | 8001 | 8002 |
| Observed response time | Slightly slower | Slightly faster |
| Retrieved context relevance | Less direct | More direct |
| Answer quality | Mostly correct | More focused |

### Experimental Results


![Two Embedding Methods](https://github.com/user-attachments/assets/9a10b713-77b3-464c-8f3d-84eaf2de490e)

### Conclusion

### Conclusion

Mixedbread performed better in this test by retrieving more directly relevant context, producing a more focused answer, and achieving a slightly faster observed response time. Its seemingly shorter context suggests that the quality of retrieved information matters more than its quantity, potentially reducing unnecessary information and computational cost. However, further testing and context length measurements are required to determine whether Mixedbread consistently outperforms Nomic.

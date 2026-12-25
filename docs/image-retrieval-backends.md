# Image retrieval backend design

## Current behavior (billing-independent)

The production/default path is `LexicalImageRetriever`: local BM25 ranking over
source names, captions, figure labels, descriptions, and extraction metadata.
It does not call OpenAI, download a model, or require API credentials. It
returns the original stored image bytes and standardized source/page metadata.

## Stable extension seam

The unified retrieval API accepts an optional `ImageRetriever` dependency.
The interface returns the same result shape regardless of backend. This keeps
the Streamlit UI and combined evidence ranking independent of the image-search
technology.

Three contracts isolate future infrastructure:

- `ImageEmbeddingProvider`: embeds query text and image bytes into a shared
  vector space.
- `ImageVectorIndex`: upserts image vectors and searches nearest neighbors.
- `ImageRetriever`: converts a query plus registered assets into evidence
  records consumed by the unified pipeline.

`SemanticImageRetriever` implements this contract. Its `index_assets()`
method embeds images during ingestion/re-indexing; `retrieve()` embeds the
query and resolves vector matches back to the original registry assets. The
current implementation is dependency-injected and tested with fakes; no real
encoder or vector database is configured yet.

## Activation after provider/billing decision

1. Select a multimodal image/text encoder whose image and text vectors share
   the same embedding space. Do not assume a text-only embedding model can
   embed image bytes.
2. Implement `ImageEmbeddingProvider` using that encoder.
3. Implement `ImageVectorIndex` using the selected persistent vector store.
4. Instantiate `SemanticImageRetriever(encoder, index)` in the ingestion and
   retrieval composition layer; call `index_assets()` for existing image
   assets and new uploads.
5. Pass the instance to `retrieve_all(..., image_retriever=...)`. No UI or
   unified-result changes should be necessary.
6. Add integration tests and verify vector persistence, model/version
   metadata, re-indexing, and fallback behavior before changing the default.

## Deliberate current limitations

- Semantic mode is an integration seam, not an active production backend.
- There is no automatic fallback from a misconfigured semantic backend to
  lexical search; configuration errors are explicit.
- Vector persistence and encoder/model selection remain deferred until the
  provider and billing decision is resolved.
- Original image bytes remain the display/evidence source. Search never
  replaces technical figures with generated images.

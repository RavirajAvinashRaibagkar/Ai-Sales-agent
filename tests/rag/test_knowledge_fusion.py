from app.rag.schemas import RetrievedChunk
from app.schemas import Evidence, RetrievalMethod
from app.tools.rag.tool import fuse_knowledge_results


def test_fusion_deduplicates_matching_content():
    knowledge = Evidence(document_id="d", chunk_id="knowledge-c0", source="guide",
                         title="Guide", content="Sales guide", relevance_score=1,
                         retrieval_method=RetrievalMethod.KEYWORD)
    rag = RetrievedChunk(document_id="d", document_version_id="v1", chunk_id="rag-c0",
                         source="knowledge:d", title="Guide", content="Sales guide",
                         score=0.8, retrieval_method=RetrievalMethod.SEMANTIC)
    results = fuse_knowledge_results([knowledge], [rag], 5)
    assert len(results) == 1
    assert results[0].content == "Sales guide"

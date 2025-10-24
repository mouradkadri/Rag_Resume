from typing import List, Dict, Optional
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_chroma import Chroma

from src import config
from src.schemas.models import CandidateProfile

class ChromaManager:
    def __init__(self):
        print(f"Initializing embedding model: {config.EMBEDDING_MODEL_NAME}...")
        self.embedding_model = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL_NAME,
            model_kwargs={'device': 'cpu'}
        )
        print("Embedding model loaded.")
        print(f"Initializing persistent vector store at: {config.CHROMA_PERSIST_DIR}")
        self.db = Chroma(
            collection_name=config.CHROMA_COLLECTION_NAME,
            embedding_function=self.embedding_model,
            persist_directory=config.CHROMA_PERSIST_DIR
        )
        print(f"Vector store ready. Documents in store: {self.db._collection.count()}")

    def _add_documents(self, documents: List[Document]):
        if not documents: return
        self.db.add_documents(documents)
        print(f"Added {len(documents)} document chunks to the vector store.")

    def add_kb_data(self, kb_records: List[dict]):
        print("Indexing knowledge base...")
        docs = [Document(page_content=r["content"], metadata=r["metadata"]) for r in kb_records]
        self._add_documents(docs)

    def add_resume(self, profile: CandidateProfile):
        docs_to_add = []
        summary_content = f"Summary: {profile.summary}\nSkills: {', '.join(profile.skills)}"
        summary_metadata = {"source": "resume", "candidate_id": profile.candidate_id, "section": "summary_skills"}
        docs_to_add.append(Document(page_content=summary_content, metadata=summary_metadata))
        
        for i, exp in enumerate(profile.work_experience):
            exp_content = f"Job: {exp.job_title} at {exp.company} ({exp.start_date} - {exp.end_date}). Responsibilities: {' '.join(exp.responsibilities)}"
            exp_metadata = {"source": "resume", "candidate_id": profile.candidate_id, "section": f"experience_{i}"}
            docs_to_add.append(Document(page_content=exp_content, metadata=exp_metadata))
        
        self._add_documents(docs_to_add)

    def search(self, query: str, k: int = 5, filter_source: Optional[str] = None) -> List[dict]:
        filter_dict = {"source": filter_source} if filter_source else {}
        results = self.db.similarity_search(query, k=k, filter=filter_dict)
        return [{"text": doc.page_content, "metadata": doc.metadata} for doc in results]
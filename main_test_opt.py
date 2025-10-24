import os
import json
import argparse
from typing import List, Optional, Dict, Set, TypedDict

# --- LangChain & LangGraph Core ---
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

# --- Data Handling & Vector Store ---
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_chroma import Chroma # UPGRADE: Replaced FAISS with Chroma
from tqdm import tqdm
import pypdf

# ==============================================================================
# CONFIGURATION
# ==============================================================================

from dotenv import load_dotenv
load_dotenv()

try:
    if "GOOGLE_API_KEY" not in os.environ:
        raise KeyError("GOOGLE_API_KEY environment variable not set.")
except KeyError as e:
    print(f"ERROR: {e}")
    exit()

# ==============================================================================
# Pantic Schemas for Structured Data
# ==============================================================================
class WorkExperience(BaseModel):
    job_title: str
    company: str
    start_date: str
    end_date: str
    responsibilities: List[str] = Field(description="List of key responsibilities and achievements.")

class Education(BaseModel):
    institution: str
    degree: str
    graduation_date: Optional[str] = None

class CandidateProfile(BaseModel):
    candidate_id: str = Field(description="The unique identifier for this candidate, taken from the <resume> tag.")
    name: str
    email: Optional[str] = None
    phone: Optional[str] = None
    summary: str = Field(description="A brief professional summary.")
    work_experience: List[WorkExperience]
    education: List[Education]
    skills: List[str] = Field(description="List of technical and soft skills.")

class BatchCandidateProfile(BaseModel):
    profiles: List[CandidateProfile] = Field(description="A list of structured profiles for each resume text provided.")


class JobRequirements(BaseModel):
    job_title: str
    standard_occupation_title: str = Field(description="The standardized occupation title, e.g., 'software developer' or 'technical director'.")
    required_skills: List[str]
    preferred_skills: List[str]
    required_years_of_experience: int
    key_responsibilities: List[str]
    
class CandidateAnalysis(BaseModel):
    candidate_id: str = Field(description="The ID of the candidate being analyzed.")
    score: int = Field(description="The suitability score from 1 to 10.")
    justification: str = Field(description="Detailed reasoning for the score.")
    pros: List[str] = Field(description="List of strengths and matching qualifications.")
    cons: List[str] = Field(description="List of weaknesses or missing qualifications.")
    regulation_check: str = Field(description="Summary of compliance with regulations.")

class BatchCandidateAnalysis(BaseModel):
    analyses: List[CandidateAnalysis] = Field(description="A list of evaluations for each candidate provided.")

# ==============================================================================
# LangGraph State Definition
# ==============================================================================
class GraphState(TypedDict):
    job_description_text: str
    regulations: Optional[str]
    structured_jd: JobRequirements
    kb_context: str
    candidate_contexts: Dict[str, Set[str]]
    candidate_analyses: List[CandidateAnalysis]
    final_ranking: List[dict]

# ==============================================================================
# External Tools (VectorDB and Parser)
# ==============================================================================

# UPGRADE: The entire VectorDB class is rewritten to use ChromaDB
class VectorDB:
    def __init__(self, embedding_model_name="all-MiniLM-L6-v2", persist_directory="./chroma_db"):
        print(f"Initializing embedding model: {embedding_model_name}...")
        self.embedding_model = HuggingFaceEmbeddings(
            model_name=embedding_model_name,
            model_kwargs={'device': 'cpu'}
        )
        print("Embedding model loaded.")
        print(f"Initializing persistent vector store at: {persist_directory}")
        self.db = Chroma(
            collection_name="resume_matcher",
            embedding_function=self.embedding_model,
            persist_directory=persist_directory
        )
        print(f"Vector store ready. Documents in store: {self.db._collection.count()}")

    def add_documents(self, documents: List[Document]):
        """Adds a list of LangChain Document objects to the ChromaDB store."""
        if not documents:
            return
        self.db.add_documents(documents)
        print(f"Added {len(documents)} document chunks to the vector store.")

    def add_kb_data(self, kb_records: List[dict]):
        print("Indexing knowledge base...")
        docs = [
            Document(page_content=record["content"], metadata=record["metadata"])
            for record in kb_records
        ]
        self.add_documents(docs)

    def add_resume(self, profile: CandidateProfile, candidate_id: str):
        docs_to_add = []
        # Summary and skills chunk
        summary_content = f"Summary: {profile.summary}\nSkills: {', '.join(profile.skills)}"
        summary_metadata = {"source": "resume", "candidate_id": candidate_id, "section": "summary_skills"}
        docs_to_add.append(Document(page_content=summary_content, metadata=summary_metadata))
        
        # Work experience chunks
        for i, exp in enumerate(profile.work_experience):
            exp_content = f"Job: {exp.job_title} at {exp.company} ({exp.start_date} - {exp.end_date}). Responsibilities: {' '.join(exp.responsibilities)}"
            exp_metadata = {"source": "resume", "candidate_id": candidate_id, "section": f"experience_{i}"}
            docs_to_add.append(Document(page_content=exp_content, metadata=exp_metadata))
        
        self.add_documents(docs_to_add)

    def search(self, query: str, k: int = 5, filter_source: Optional[str] = None) -> List[dict]:
        """Searches the vector store with an optional metadata filter."""
        filter_dict = {}
        if filter_source:
            filter_dict = {"source": filter_source}
            
        results = self.db.similarity_search(query, k=k, filter=filter_dict)
        
        # Format results to match the expected dictionary structure
        formatted_results = [
            {"text": doc.page_content, "metadata": doc.metadata}
            for doc in results
        ]
        return formatted_results


# FALLBACK: DocumentParser is upgraded with robust fallback logic
class DocumentParser:
    def __init__(self, model_name="gemini-2.5-flash"):
        llm = ChatGoogleGenerativeAI(model=model_name, temperature=0.0)
        
        # BATCH parser for high efficiency
        self.batch_parser = PydanticOutputParser(pydantic_object=BatchCandidateProfile)
        batch_prompt = ChatPromptTemplate.from_template(
            "You are an expert HR data extraction system. Analyze the following list of resume texts, each enclosed in <resume> tags with a unique id.\n"
            "For each resume, extract the information into a JSON object adhering strictly to the CandidateProfile schema.\n"
            "CRITICAL: You MUST set the 'candidate_id' field in each JSON object to the 'id' from its corresponding <resume> tag.\n"
            "Return a single JSON object containing a 'profiles' list with all the extracted candidate profiles.\n\n"
            "{format_instructions}\n\n"
            "--- START RESUMES ---\n{resume_texts_block}\n--- END RESUMES ---"
        )
        self.batch_chain = batch_prompt | llm | self.batch_parser

        # SINGLE parser for fallback robustness
        self.single_parser = PydanticOutputParser(pydantic_object=CandidateProfile)
        single_prompt = ChatPromptTemplate.from_template(
             "You are an expert HR data extraction system. Analyze the following resume text, which is enclosed in a <resume> tag with a unique id.\n"
             "Extract the information into a JSON object adhering strictly to the CandidateProfile schema.\n"
             "CRITICAL: You MUST set the 'candidate_id' field in the JSON object to the 'id' from the <resume> tag.\n\n"
             "{format_instructions}\n\n"
             "--- START RESUME ---\n<resume id='{candidate_id}'>\n{resume_text}\n</resume>\n--- END RESUME ---"
        )
        self.single_chain = single_prompt | llm | self.single_parser

    def _load_pdf_text(self, file_path: str) -> str:
        text = ""
        try:
            reader = pypdf.PdfReader(file_path)
            for page in reader.pages:
                text += page.extract_text() or ""
            return text.strip()
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return ""

    def _parse_single_to_json(self, resume_data: Dict[str, str]) -> Optional[CandidateProfile]:
        """Parses a single resume text. Used as a fallback."""
        try:
            return self.single_chain.invoke({
                "candidate_id": resume_data['id'],
                "resume_text": resume_data['text'],
                "format_instructions": self.single_parser.get_format_instructions(),
            })
        except Exception as e:
            print(f"  - FAILED to parse resume ID '{resume_data['id']}' individually. Error: {e}")
            return None

    def parse_batch_to_json(self, resume_data: List[Dict[str, str]]) -> List[CandidateProfile]:
        """Tries to parse a batch, but falls back to individual parsing if the batch fails."""
        if not resume_data:
            return []
            
        print(f"Parsing a batch of {len(resume_data)} resumes...")
        
        resume_texts_block = "\n\n".join([f"<resume id='{item['id']}'>\n{item['text']}\n</resume>" for item in resume_data])
        
        try:
            # Attempt the high-efficiency batch call first
            result = self.batch_chain.invoke({
                "resume_texts_block": resume_texts_block,
                "format_instructions": self.batch_parser.get_format_instructions()
            })
            print("  - Batch parsing successful.")
            return result.profiles
        except Exception as e:
            # FALLBACK LOGIC
            print(f"\n--- BATCH PARSING FAILED: {e} ---")
            print("Switching to robust individual parsing for this batch...")
            
            successful_profiles = []
            for item in tqdm(resume_data, desc="Individual Fallback", leave=False):
                profile = self._parse_single_to_json(item)
                if profile:
                    successful_profiles.append(profile)
            
            print(f"  - Fallback complete. Successfully parsed {len(successful_profiles)}/{len(resume_data)} resumes from the failed batch.")
            return successful_profiles


# ==============================================================================
# The LangGraph Agent Workflow
# ==============================================================================
class ResumeAgentWorkflow:
    def __init__(self, vector_db: VectorDB):
        self.vector_db = vector_db
        # Use a real, powerful model for all tasks
        self.model_name = "gemini-2.5-flash" 
        self.jd_parser, self.jd_parser_chain = self._create_jd_parser_chain()
        self.batch_analysis_parser, self.batch_analysis_chain = self._create_batch_analysis_chain()

    def _create_jd_parser_chain(self):
        llm = ChatGoogleGenerativeAI(model=self.model_name, temperature=0.0)
        parser = PydanticOutputParser(pydantic_object=JobRequirements)
        prompt = ChatPromptTemplate.from_template(
            "You are an expert HR analyst. Analyze the job description below.\n"
            "1. Extract key requirements into the specified JSON schema.\n"
            "2. Identify the most appropriate 'standard_occupation_title' from a general list of professions.\n\n"
            "{format_instructions}\n\n"
            "Job Description Text: --- {jd_text} ---"
        )
        return parser, prompt | llm | parser

    def _create_batch_analysis_chain(self):
        llm = ChatGoogleGenerativeAI(model=self.model_name, temperature=0.0)
        parser = PydanticOutputParser(pydantic_object=BatchCandidateAnalysis)
        prompt = ChatPromptTemplate.from_template(
            "You are an expert Talent Acquisition Specialist. Evaluate a list of candidates based on the provided information.\n"
            "**1. Job Description Requirements:** ```json {jd_requirements} ```\n"
            "**2. Official Occupation Competency Profile:** --- {kb_context} ---\n"
            "**Optional Company Regulations to Enforce:** {regulations}\n\n"
            "**Candidates to Evaluate:**\n"
            "--- START CANDIDATES ---\n"
            "{candidate_eval_block}\n"
            "--- END CANDIDATES ---\n\n"
            "**Your Task:** For each candidate provided in the block above, compare their resume against BOTH the JD and the official profile. "
            "Check for regulation compliance. Provide a score from 1-10 and a detailed justification for each one.\n"
            "Return the full list of evaluations in the specified JSON format.\n"
            "{format_instructions}"
        )
        return parser, prompt | llm | parser

    ### NODE DEFINITIONS ###
    def deconstruct_jd(self, state: GraphState) -> Dict:
        print("--- Node: Deconstructing Job Description ---")
        structured_jd = self.jd_parser_chain.invoke({
            "jd_text": state['job_description_text'],
            "format_instructions": self.jd_parser.get_format_instructions()
        })
        return {"structured_jd": structured_jd}

    def retrieve_kb_context(self, state: GraphState) -> Dict:
        print("--- Node: Retrieving KB Context ---")
        structured_jd = state['structured_jd']
        kb_query = f"Required competencies for the occupation of '{structured_jd.standard_occupation_title}'"
        kb_results = self.vector_db.search(kb_query, k=1, filter_source="ESCO_dataset_v1")
        kb_context = kb_results[0]['text'] if kb_results else "No standard occupation profile found."
        return {"kb_context": kb_context}

    def retrieve_candidate_chunks(self, state: GraphState) -> Dict:
        print("--- Node: Retrieving Candidate Chunks ---")
        structured_jd = state['structured_jd']
        queries = [
            f"Candidate with experience in {', '.join(structured_jd.required_skills)}",
            f"Professional experience with {structured_jd.job_title} responsibilities"
        ]
        retrieved_context = {}
        for query in queries:
            for res in self.vector_db.search(query, k=15, filter_source="resume"):
                candidate_id = res['metadata']['candidate_id']
                retrieved_context.setdefault(candidate_id, set()).add(res['text'])
        return {"candidate_contexts": retrieved_context}

    def analyze_candidates(self, state: GraphState) -> Dict:
        candidate_count = len(state['candidate_contexts'])
        if not candidate_count:
            print("--- Node: Analyze Candidates --- No candidates found to analyze.")
            return {"candidate_analyses": []}

        print(f"--- Node: Analyzing {candidate_count} Candidates (in a single batch) ---")

        candidate_eval_block = []
        for cid, context_set in state['candidate_contexts'].items():
            context_str = "\n---\n".join(list(context_set))
            candidate_eval_block.append(f"CANDIDATE_ID: {cid}\nRESUME_CONTEXT:\n{context_str}\n")
        
        full_candidate_block = "\n========================\n".join(candidate_eval_block)

        analyses = []
        try:
            batch_result = self.batch_analysis_chain.invoke({
                "jd_requirements": state['structured_jd'].model_dump_json(indent=2),
                "kb_context": state['kb_context'],
                "regulations": state['regulations'] or "No special regulations provided.",
                "candidate_eval_block": full_candidate_block,
                "format_instructions": self.batch_analysis_parser.get_format_instructions()
            })
            analyses = batch_result.analyses
        except Exception as e:
            print(f"Could not perform batch analysis: {e}")
        
        return {"candidate_analyses": analyses}
        
    def rank_and_finalize(self, state: GraphState) -> Dict:
        print("--- Node: Finalizing Ranks ---")
        analyses = [analysis.model_dump() for analysis in state['candidate_analyses']]
        sorted_analyses = sorted(analyses, key=lambda x: x.get('score', 0), reverse=True)
        return {"final_ranking": sorted_analyses}

# ==============================================================================
# MAIN WORKFLOW
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Highly Optimized RAG Agent for Resume Matching using LangGraph.")
    parser.add_argument("--resumes-folder", type=str, required=True, help="Path to the folder containing resume PDF files.")
    parser.add_argument("--job-description-file", type=str, required=True, help="Path to the text file containing the job description.")
    parser.add_argument("--regulations", type=str, default=None, help="Optional text describing company regulations.")
    parser.add_argument("--batch-size", type=int, default=10, help="Number of resumes to parse in a single API call.")
    args = parser.parse_args()

    kb_filename = "skills_kb.json"

    try:
        with open(args.job_description_file, "r", encoding='utf-8') as f: job_desc = f.read()
        with open(kb_filename, 'r', encoding='utf-8') as f: knowledge_base_data = json.load(f)
    except FileNotFoundError as e:
        print(f"Error: A required file was not found: {e}")
        return
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from '{kb_filename}'. Please check file format.")
        return

    vector_db = VectorDB()
    # Note: If the KB is already indexed, you could add logic to skip this.
    # For simplicity, we re-index it each time. Chroma handles duplicates.
    vector_db.add_kb_data(knowledge_base_data)
    
    doc_parser = DocumentParser()
    resume_files = [f for f in os.listdir(args.resumes_folder) if f.lower().endswith(".pdf")]
    
    print("\n--- Parsing and Indexing Resumes with Fallback Logic ---")
    
    # Step 1: Read all resume texts into memory first.
    resume_data_to_process = []
    for filename in tqdm(resume_files, desc="Loading PDF files"):
        file_path = os.path.join(args.resumes_folder, filename)
        text = doc_parser._load_pdf_text(file_path)
        if text:
            resume_id = os.path.splitext(filename)[0]
            resume_data_to_process.append({"id": resume_id, "text": text})

    # Step 2: Process the loaded texts in batches and add to VectorDB.
    for i in tqdm(range(0, len(resume_data_to_process), args.batch_size), desc="Processing Resume Batches"):
        batch_data = resume_data_to_process[i:i + args.batch_size]
        
        # This call is now robust due to the internal fallback logic.
        parsed_profiles = doc_parser.parse_batch_to_json(batch_data)
        
        if not parsed_profiles:
            # This will now only trigger if the batch AND the fallback fail for all items.
            failed_ids = [d['id'] for d in batch_data]
            print(f"Skipping entire batch starting with '{failed_ids[0]}' as no profiles could be parsed.")
            continue
        
        for profile in parsed_profiles:
            vector_db.add_resume(profile, profile.candidate_id)

    # --- GRAPH EXECUTION (remains the same) ---
    workflow = StateGraph(GraphState)
    agent_workflow = ResumeAgentWorkflow(vector_db)
    
    workflow.add_node("deconstruct_jd", agent_workflow.deconstruct_jd)
    workflow.add_node("retrieve_kb_context", agent_workflow.retrieve_kb_context)
    workflow.add_node("retrieve_candidate_chunks", agent_workflow.retrieve_candidate_chunks)
    workflow.add_node("analyze_candidates", agent_workflow.analyze_candidates)
    workflow.add_node("rank_and_finalize", agent_workflow.rank_and_finalize)

    workflow.set_entry_point("deconstruct_jd")
    workflow.add_edge("deconstruct_jd", "retrieve_kb_context")
    workflow.add_edge("retrieve_kb_context", "retrieve_candidate_chunks")
    workflow.add_edge("retrieve_candidate_chunks", "analyze_candidates")
    workflow.add_edge("analyze_candidates", "rank_and_finalize")
    workflow.add_edge("rank_and_finalize", END)
    
    app = workflow.compile()
    
    print("\n--- Invoking LangGraph Workflow ---")
    initial_state = {"job_description_text": job_desc, "regulations": args.regulations}
    final_state = app.invoke(initial_state)

    print("\n\n--- Top Matched Candidates ---")
    ranked_candidates = final_state.get('final_ranking', [])
    if not ranked_candidates:
        print("No candidates were successfully analyzed.")
    else:
        for i, candidate in enumerate(ranked_candidates[:10]): # Show top 10
            print(f"\n--- Rank #{i+1} ---")
            print(f"Candidate ID: {candidate.get('candidate_id')}")
            print(f"Score: {candidate.get('score')}/10")
            print(f"Justification: {candidate.get('justification')}")
            print(f"Pros: {', '.join(candidate.get('pros', []))}")
            print(f"Cons: {', '.join(candidate.get('cons', []))}")
            print(f"Regulation Check: {candidate.get('regulation_check')}")
            print("------------------------")

if __name__ == "__main__":
    main()
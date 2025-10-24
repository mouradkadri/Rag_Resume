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
import numpy as np
import faiss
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
# Pydantic Schemas for Structured Data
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
    name: str
    email: Optional[str] = None
    phone: Optional[str] = None
    summary: str = Field(description="A brief professional summary.")
    work_experience: List[WorkExperience]
    education: List[Education]
    skills: List[str] = Field(description="List of technical and soft skills.")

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

# OPTIMIZATION: New schema for batch processing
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
class VectorDB:
    def __init__(self, embedding_model_name="all-MiniLM-L6-v2"):
        print(f"Initializing local embedding model: {embedding_model_name}...")
        self.embedding_model = HuggingFaceEmbeddings(
            model_name=embedding_model_name,
            model_kwargs={'device': 'cpu'}
        )
        print("Local embedding model loaded.")
        self.chunks = []
        self.metadata = []
        self.index = None

    def _embed_and_add(self, chunks: List[str], metadata: List[dict]):
        if not chunks: return
        new_embeddings = self.embedding_model.embed_documents(chunks)
        if self.index is None:
            dimension = len(new_embeddings[0])
            self.index = faiss.IndexFlatL2(dimension)
        self.index.add(np.array(new_embeddings, dtype=np.float32))
        self.chunks.extend(chunks)
        self.metadata.extend(metadata)

    def add_kb_data(self, kb_records: List[dict]):
        print("Indexing knowledge base...")
        kb_chunks = [record["content"] for record in kb_records]
        kb_metadata = [record["metadata"] for record in kb_records]
        self._embed_and_add(kb_chunks, kb_metadata)
        print(f"Indexed {len(kb_chunks)} records from the knowledge base.")

    def add_resume(self, profile: CandidateProfile, candidate_id: str):
        resume_chunks, resume_metadata = [], []
        resume_chunks.append(f"Summary: {profile.summary}\nSkills: {', '.join(profile.skills)}")
        resume_metadata.append({"source": "resume", "candidate_id": candidate_id, "section": "summary_skills"})
        for i, exp in enumerate(profile.work_experience):
            resume_chunks.append(f"Job: {exp.job_title} at {exp.company} ({exp.start_date} - {exp.end_date}). Responsibilities: {' '.join(exp.responsibilities)}")
            resume_metadata.append({"source": "resume", "candidate_id": candidate_id, "section": f"experience_{i}"})
        self._embed_and_add(resume_chunks, resume_metadata)

    def search(self, query: str, k: int = 5, filter_source: Optional[str] = None) -> List[dict]:
        if self.index is None: return []
        query_embedding = self.embedding_model.embed_query(query)
        # Search the entire index to ensure we can filter effectively
        distances, indices = self.index.search(np.array([query_embedding], dtype=np.float32), self.index.ntotal)
        results = []
        for i in indices[0]:
            if len(results) >= k: break
            meta = self.metadata[i]
            if filter_source is None or meta.get('source') == filter_source:
                results.append({"text": self.chunks[i], "metadata": meta})
        return results

class DocumentParser:
    # NOTE: Replaced non-existent model "gemini-2.5-flash" with "gemini-1.5-flash"
    def __init__(self, model_name="gemini-2.5-flash"):
        llm = ChatGoogleGenerativeAI(model=model_name, temperature=0.0)
        self.parser = PydanticOutputParser(pydantic_object=CandidateProfile)
        prompt = ChatPromptTemplate.from_template(
            "You are an expert HR data extraction system. Analyze the following resume text and extract information into a JSON object.\n"
            "Adhere strictly to the provided schema.\n\n"
            "{format_instructions}\n\n"
            "Resume Text: --- {resume_text} ---"
        )
        self.chain = prompt | llm | self.parser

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

    def parse_to_json(self, file_path: str) -> Optional[CandidateProfile]:
        print(f"Parsing resume: {os.path.basename(file_path)}...")
        resume_text = self._load_pdf_text(file_path)
        if not resume_text: return None
        try:
            return self.chain.invoke({
                "resume_text": resume_text,
                "format_instructions": self.parser.get_format_instructions()
            })
        except Exception as e:
            print(f"Error parsing resume {file_path} with LangChain: {e}")
            return None

# ==============================================================================
# The LangGraph Agent Workflow
# ==============================================================================
class ResumeAgentWorkflow:
    def __init__(self, vector_db: VectorDB):
        self.vector_db = vector_db
        # NOTE: Replaced non-existent model "gemini-2.5-flash" with "gemini-1.5-flash"
        self.model_name = "gemini-2.5-flash" 
        self.jd_parser, self.jd_parser_chain = self._create_jd_parser_chain()
        # OPTIMIZATION: Create the batch analysis chain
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

    # OPTIMIZATION: New method for creating a batch analysis chain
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
            # Increase k to get a wider pool for the single analysis call
            for res in self.vector_db.search(query, k=15, filter_source="resume"):
                candidate_id = res['metadata']['candidate_id']
                retrieved_context.setdefault(candidate_id, set()).add(res['text'])
        return {"candidate_contexts": retrieved_context}

    # OPTIMIZATION: Rewritten node for batch analysis
    def analyze_candidates(self, state: GraphState) -> Dict:
        candidate_count = len(state['candidate_contexts'])
        if not candidate_count:
            print("--- Node: Analyze Candidates --- No candidates found to analyze.")
            return {"candidate_analyses": []}

        print(f"--- Node: Analyzing {candidate_count} Candidates (in a single batch) ---")

        # 1. Construct the block of text containing all candidate info
        candidate_eval_block = []
        for cid, context_set in state['candidate_contexts'].items():
            context_str = "\n---\n".join(list(context_set))
            candidate_eval_block.append(f"CANDIDATE_ID: {cid}\nRESUME_CONTEXT:\n{context_str}\n")
        
        full_candidate_block = "\n========================\n".join(candidate_eval_block)

        # 2. Make a single API call
        analyses = []
        try:
            batch_result = self.batch_analysis_chain.invoke({
                "jd_requirements": state['structured_jd'].model_dump_json(indent=2),
                "kb_context": state['kb_context'],
                "regulations": state['regulations'] or "No special regulations provided.",
                "candidate_eval_block": full_candidate_block,
                "format_instructions": self.batch_analysis_parser.get_format_instructions()
            })
            # The result is a BatchCandidateAnalysis object, we need the list inside
            analyses = batch_result.analyses
        except Exception as e:
            print(f"Could not perform batch analysis: {e}")
            # Optional: Implement a fallback to single analysis here if desired
        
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
    parser = argparse.ArgumentParser(description="RAG Agent for Resume Parsing and Matching using LangGraph.")
    parser.add_argument("--resumes-folder", type=str, required=True, help="Path to the folder containing resume PDF files.")
    parser.add_argument("--job-description-file", type=str, required=True, help="Path to the text file containing the job description.")
    parser.add_argument("--regulations", type=str, default=None, help="Optional text describing company regulations.")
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
    vector_db.add_kb_data(knowledge_base_data)
    
    doc_parser = DocumentParser()
    resume_files = [f for f in os.listdir(args.resumes_folder) if f.lower().endswith(".pdf")]
    
    print("\n--- Parsing and Indexing Resumes ---")
    for filename in tqdm(resume_files, desc="Processing Resumes"):
        file_path = os.path.join(args.resumes_folder, filename)
        profile = doc_parser.parse_to_json(file_path)
        if profile:
            vector_db.add_resume(profile, os.path.splitext(filename)[0])
        else:
            print(f"Skipping {filename} due to parsing error.")

    # Build the graph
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
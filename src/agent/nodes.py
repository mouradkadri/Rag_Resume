from typing import Dict
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src import config
from src.schemas.models import GraphState, JobRequirements, BatchCandidateAnalysis
from src.vector_store.chroma_manager import ChromaManager

class AgentNodes:
    def __init__(self, vector_db: ChromaManager):
        self.vector_db = vector_db
        llm = ChatGoogleGenerativeAI(model=config.LLM_MODEL_NAME, temperature=0.0)

        # Chain for JD Parsing
        self.jd_parser = PydanticOutputParser(pydantic_object=JobRequirements)
        jd_prompt = ChatPromptTemplate.from_template(
            "You are an expert HR analyst. Analyze the job description below.\n"
            "1. Extract key requirements into the specified JSON schema.\n"
            "2. Identify the most appropriate 'standard_occupation_title' from a general list of professions.\n\n"
            "{format_instructions}\n\nJob Description Text: --- {jd_text} ---"
        )
        self.jd_parser_chain = jd_prompt | llm | self.jd_parser

        # Chain for Batch Candidate Analysis
        self.batch_analysis_parser = PydanticOutputParser(pydantic_object=BatchCandidateAnalysis)
        analysis_prompt = ChatPromptTemplate.from_template(
            "You are an expert Talent Acquisition Specialist. Evaluate a list of candidates based on the provided information.\n"
            "**1. Job Description Requirements:** ```json {jd_requirements} ```\n"
            "**2. Official Occupation Competency Profile:** --- {kb_context} ---\n"
            "**Optional Company Regulations to Enforce:** {regulations}\n\n"
            "**Candidates to Evaluate:**\n--- START CANDIDATES ---\n{candidate_eval_block}\n--- END CANDIDATES ---\n\n"
            "**Your Task:** For each candidate provided, compare their resume against BOTH the JD and the official profile. "
            "Check for regulation compliance. Provide a score from 1-10 and a detailed justification for each one.\n"
            "Return the full list of evaluations in the specified JSON format.\n{format_instructions}"
        )
        self.batch_analysis_chain = analysis_prompt | llm | self.batch_analysis_parser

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
            print("--- Node: Analyze Candidates --- No candidates found.")
            return {"candidate_analyses": []}

        print(f"--- Node: Analyzing {candidate_count} Candidates (in a single batch) ---")
        candidate_eval_block = "\n========================\n".join([
            f"CANDIDATE_ID: {cid}\nRESUME_CONTEXT:\n" + "\n---\n".join(list(context_set))
            for cid, context_set in state['candidate_contexts'].items()
        ])
        
        try:
            batch_result = self.batch_analysis_chain.invoke({
                "jd_requirements": state['structured_jd'].model_dump_json(indent=2),
                "kb_context": state['kb_context'],
                "regulations": state['regulations'] or "No special regulations provided.",
                "candidate_eval_block": candidate_eval_block,
                "format_instructions": self.batch_analysis_parser.get_format_instructions()
            })
            analyses = batch_result.analyses
        except Exception as e:
            print(f"Could not perform batch analysis: {e}")
            analyses = []
        
        return {"candidate_analyses": analyses}
        
    def rank_and_finalize(self, state: GraphState) -> Dict:
        print("--- Node: Finalizing Ranks ---")
        analyses = [analysis.model_dump() for analysis in state['candidate_analyses']]
        sorted_analyses = sorted(analyses, key=lambda x: x.get('score', 0), reverse=True)
        return {"final_ranking": sorted_analyses}
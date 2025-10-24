from typing import List, Optional, Dict
from tqdm import tqdm
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src import config
from src.schemas.models import CandidateProfile, BatchCandidateProfile

class ResumeParser:
    def __init__(self):
        llm = ChatGoogleGenerativeAI(model=config.LLM_MODEL_NAME, temperature=0.0)
        
        # BATCH parser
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

        # SINGLE parser for fallback
        self.single_parser = PydanticOutputParser(pydantic_object=CandidateProfile)
        single_prompt = ChatPromptTemplate.from_template(
             "You are an expert HR data extraction system. Analyze the following resume text, which is enclosed in a <resume> tag with a unique id.\n"
             "Extract the information into a JSON object adhering strictly to the CandidateProfile schema.\n"
             "CRITICAL: You MUST set the 'candidate_id' field in the JSON object to the 'id' from the <resume> tag.\n\n"
             "{format_instructions}\n\n"
             "--- START RESUME ---\n<resume id='{candidate_id}'>\n{resume_text}\n</resume>\n--- END RESUME ---"
        )
        self.single_chain = single_prompt | llm | self.single_parser

    def _parse_single_to_json(self, resume_data: Dict[str, str]) -> Optional[CandidateProfile]:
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
        if not resume_data: return []
        print(f"Parsing a batch of {len(resume_data)} resumes...")
        resume_texts_block = "\n\n".join([f"<resume id='{item['id']}'>\n{item['text']}\n</resume>" for item in resume_data])
        
        try:
            result = self.batch_chain.invoke({
                "resume_texts_block": resume_texts_block,
                "format_instructions": self.batch_parser.get_format_instructions()
            })
            print("  - Batch parsing successful.")
            return result.profiles
        except Exception as e:
            print(f"\n--- BATCH PARSING FAILED: {e} ---\nSwitching to robust individual parsing for this batch...")
            successful_profiles = [p for item in tqdm(resume_data, desc="Individual Fallback") if (p := self._parse_single_to_json(item))]
            print(f"  - Fallback complete. Successfully parsed {len(successful_profiles)}/{len(resume_data)} resumes.")
            return successful_profiles
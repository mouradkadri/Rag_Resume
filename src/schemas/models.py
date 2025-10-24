from typing import List, Optional, Dict, Set, TypedDict
from pydantic import BaseModel, Field

# --- Raw Data Schemas ---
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

# --- Job Description and Analysis Schemas ---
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

# --- LangGraph State Definition ---
class GraphState(TypedDict):
    job_description_text: str
    regulations: Optional[str]
    structured_jd: JobRequirements
    kb_context: str
    candidate_contexts: Dict[str, Set[str]]
    candidate_analyses: List[CandidateAnalysis]
    final_ranking: List[dict]
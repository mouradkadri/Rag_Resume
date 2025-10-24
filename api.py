import os
import json
from datetime import datetime
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src import config
from src.vector_store.chroma_manager import ChromaManager
from src.agent.nodes import AgentNodes
from src.agent.graph import create_workflow

# --- API Initialization ---
app = FastAPI(
    title="Resume Agent API",
    description="An API for analyzing resumes against a job description.",
    version="1.0.0"
)

# --- Global Objects (Initialized once on startup) ---
# This is crucial for performance. We don't want to reload models on every request.
try:
    vector_db_manager = ChromaManager()
    agent_nodes_handler = AgentNodes(vector_db_manager)
    workflow_app = create_workflow(agent_nodes_handler)
    print("API ready to receive requests.")
except Exception as e:
    print(f"FATAL: Could not initialize API components. Error: {e}")
    # In a real production environment, you might want to exit or use a health check to prevent the server from running.
    workflow_app = None


# --- API Request and Response Models ---
class AnalysisRequest(BaseModel):
    job_description_file: str = "data/job_descriptions/job_desc.txt"
    regulations: Optional[str] = None

class AnalysisResponse(BaseModel):
    job_title: str
    ranking: List[dict]

# --- API Endpoint ---
@app.post("/analyze-resumes", response_model=AnalysisResponse)
async def analyze_resumes(request: AnalysisRequest):
    """
    Triggers the full resume analysis workflow.
    It reads the specified job description, runs it against the pre-indexed
    resumes in the vector database, and returns a ranked list of candidates.
    """
    if not workflow_app:
        raise HTTPException(status_code=503, detail="Service Unavailable: Workflow is not initialized.")

    try:
        with open(request.job_description_file, "r", encoding='utf-8') as f:
            job_desc_text = f.read()
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Job description file not found at: {request.job_description_file}")

    print(f"Received request for job description: {request.job_description_file}")

    # Define the initial state for the LangGraph workflow
    initial_state = {
        "job_description_text": job_desc_text,
        "regulations": request.regulations,
    }

    # Invoke the workflow
    final_state = workflow_app.invoke(initial_state)

    # Extract the final ranking and structured job description
    ranked_candidates = final_state.get('final_ranking', [])
    structured_jd = final_state.get('structured_jd')

    if not structured_jd:
         raise HTTPException(status_code=500, detail="Failed to parse job description.")

    # --- Save the output to a JSON file ---
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"analysis_{timestamp}.json"
    output_path = os.path.join(config.OUTPUT_DIR, output_filename)
    
    response_data = {
        "job_title": structured_jd.job_title,
        "ranking": ranked_candidates
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(response_data, f, indent=4)
    print(f"Saved analysis output to {output_path}")
    
    return response_data

@app.get("/")
def read_root():
    return {"message": "Welcome to the Resume Agent API. Use the /docs endpoint to see the API documentation."}
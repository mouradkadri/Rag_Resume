import os
import sys  # Import sys to exit gracefully
import json
import argparse
from tqdm import tqdm

# We will wrap the imports that might fail in the try block as well
# to make sure we catch everything.

def process_and_index_resumes(vector_db, resumes_folder: str, batch_size: int):
    """Loads, parses, and indexes all resumes from a folder."""
    # This import is safe here as it will only be called after the main imports succeed
    from src.data_processing.resume_parser import ResumeParser
    from src.data_processing.pdf_loader import load_pdf_text

    doc_parser = ResumeParser()
    resume_files = [f for f in os.listdir(resumes_folder) if f.lower().endswith(".pdf")]
    
    print("\n--- Parsing and Indexing Resumes with Fallback Logic ---")
    
    resume_data_to_process = []
    for filename in tqdm(resume_files, desc="Loading PDF files"):
        file_path = os.path.join(resumes_folder, filename)
        text = load_pdf_text(file_path)
        if text:
            resume_data_to_process.append({"id": os.path.splitext(filename)[0], "text": text})

    for i in tqdm(range(0, len(resume_data_to_process), batch_size), desc="Processing Resume Batches"):
        batch_data = resume_data_to_process[i:i + batch_size]
        parsed_profiles = doc_parser.parse_batch_to_json(batch_data)
        for profile in parsed_profiles:
            vector_db.add_resume(profile)

def main():
    # This top-level try-except block will catch any error during initialization or execution
    try:
        # Moved imports inside to ensure they are covered by the error handler
        from src import config
        from src.vector_store.chroma_manager import ChromaManager
        from src.agent.nodes import AgentNodes
        from src.agent.graph import create_workflow

        parser = argparse.ArgumentParser(description="Resume Matching Agent using LangGraph.")
        parser.add_argument("--resumes-folder", type=str, required=True, help="Path to the folder with resume PDFs.")
        parser.add_argument("--job-description-file", type=str, required=True, help="Path to the job description text file.")
        parser.add_argument("--regulations", type=str, default=None, help="Optional text describing company regulations.")
        parser.add_argument("--batch-size", type=int, default=5, help="Number of resumes to parse in a single API call.")
        parser.add_argument("--re-index", action='store_true', help="Force re-indexing of all resumes.")
        args = parser.parse_args()

        # --- Initialization ---
        print("Initializing application components...")
        vector_db = ChromaManager()
        agent_nodes = AgentNodes(vector_db)
        workflow_app = create_workflow(agent_nodes)
        
        # --- Data Loading ---
        print("Loading data files...")
        with open(args.job_description_file, "r", encoding='utf-8') as f: job_desc = f.read()
        with open(config.KNOWLEDGE_BASE_PATH, 'r', encoding='utf-8') as f: knowledge_base = json.load(f)

        # --- Indexing (KB and Resumes) ---
        vector_db.add_kb_data(knowledge_base)
        if args.re_index:
            process_and_index_resumes(vector_db, args.resumes_folder, args.batch_size)
        else:
            print("Skipping resume indexing. Use --re-index to process resumes.")

        # --- Workflow Execution ---
        print("\n--- Invoking LangGraph Workflow ---")
        initial_state = {"job_description_text": job_desc, "regulations": args.regulations}
        final_state = workflow_app.invoke(initial_state)

        # --- Display Results ---
        print("\n\n--- Top Matched Candidates ---")
        ranked_candidates = final_state.get('final_ranking', [])
        if not ranked_candidates:
            print("No candidates were successfully analyzed.")
        else:
            for i, candidate in enumerate(ranked_candidates[:10]):
                print(f"\n--- Rank #{i+1} ---")
                print(f"Candidate ID: {candidate.get('candidate_id')}")
                print(f"Score: {candidate.get('score')}/10")
                print(f"Justification: {candidate.get('justification')}")
                print("------------------------")
        
        print("\n--- Script finished successfully ---")

    except ImportError as e:
        print("\n--- FATAL ERROR: IMPORT FAILED ---")
        print(f"Error: {e}")
        print("\nThis is likely due to how you are running the script.")
        print("Because this is a package, you must run it with the '-m' flag.")
        print("Try this command instead:")
        print("python -m main --resumes-folder ...\n")
        sys.exit(1) # Exit with a non-zero status code to indicate failure

    except FileNotFoundError as e:
        print(f"\n--- FATAL ERROR: FILE NOT FOUND ---")
        print(f"Error: A required file or folder could not be found.")
        print(f"Details: {e}")
        sys.exit(1)

    except Exception as e:
        print(f"\n--- AN UNEXPECTED ERROR OCCURRED ---")
        print(f"Error: {type(e).__name__} - {e}")
        # For debugging, you might want a full traceback:
        # import traceback
        # traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
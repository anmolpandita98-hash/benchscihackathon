import uuid
import sqlite3
import json
import google.generativeai as genai
import ollama
import os
import requests

# Set up SQLite DB (Mocking Firestore)
DB_PATH = "agent_state.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS tasks (
            id TEXT PRIMARY KEY,
            query TEXT,
            status TEXT,
            subtasks TEXT,
            current_step INTEGER,
            result TEXT,
            hitl_pending BOOLEAN
        )
    ''')
    conn.commit()
    conn.close()

init_db()

class CoInvestigatorAgent:
    def __init__(self):
        from dotenv import load_dotenv
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY") or "AIzaSyBmZL3eSxNG_vf_eGvcjm-pNIMZpCYmpO4"
        genai.configure(api_key=api_key)
        self.model = "llama3"
        self.gemini_model = "gemini-2.5-flash"
        self.evidence_graph = [] # Basic list of discovered entities/links
        from rag import get_rag_engine
        self.rag = get_rag_engine()

    def plan_workflow(self, query):
        """Decompose request into 2-3 logical, dependency-aware subtasks."""
        prompt = f"""
You are an expert Biomedical Co-Investigator.
Decompose the following complex research request into a JSON array of 2-3 logical subtasks.
Each subtask must list its objective and specify if it depends on a previous step's discovery.

Request: {query}

Guidelines:
- Step 1: Broad conceptual search or entity identification.
- Step 2: Deep mechanism investigation or specific entity relationship search.
- Step 3: Synthesis and cross-link validation.

Output ONLY valid JSON:
[
  {{"step": 1, "action": "Identify the primary molecular mechanism of...", "status": "PENDING", "dependency": null}},
  {{"step": 2, "action": "Search for links between [Step 1 Result] and...", "status": "PENDING", "dependency": 1}}
]
"""
        try:
            print(f"Decomposing objective with local Ollama ({self.model})...")
            response = ollama.generate(
                model=self.model, 
                prompt=prompt,
                format="json"
            )
            subtasks = json.loads(response['response'])
        except Exception as e:
            print(f"Ollama task planning failed: {e}. Falling back to Gemini...")
            try:
                model = genai.GenerativeModel(self.gemini_model)
                response = model.generate_content(
                    prompt,
                    generation_config=genai.GenerationConfig(response_mime_type="application/json")
                )
                subtasks = json.loads(response.text)
            except Exception as fe:
                print(f"Gemini fallback also failed: {fe}")
                subtasks = [{"step": 1, "action": f"General search for {query}", "status": "PENDING", "dependency": None}]

            
        return subtasks

    def create_task(self, query):
        task_id = str(uuid.uuid4())
        subtasks = self.plan_workflow(query)
        
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO tasks (id, query, status, subtasks, current_step, result, hitl_pending) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (task_id, query, "RUNNING", json.dumps(subtasks), 0, "", False)
        )
        conn.commit()
        conn.close()
        return task_id

    def get_task(self, task_id):
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM tasks WHERE id = ?", (task_id,))
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return dict(row)
        return None

    def construct_evidence_graph(self, task_id):
        """Analyze discoveries to build a logical evidence chain."""
        task = self.get_task(task_id)
        if not task: return
        
        entities = self.evidence_graph
        prompt = f"""
You are a Biomedical Knowledge Graph Agent.
Given the following discoveries and entities: {entities}
Synthesize a logical evidence graph linking these concepts into a "Symmetric Bridge".
Example: [Entity A] -> [Mechanism B] -> [Clinical Outcome C]
Discoveries: {task['result']}
Output a concise "Evidence Graph" summary.
"""
        try:
            print("Synthesizing evidence graph with Ollama...")
            response = ollama.generate(model=self.model, prompt=prompt)
            graph_summary = response['response']
            self._update_task_state(task_id, result=f"{task['result']}\n\n### 🧬 Final Evidence Graph:\n{graph_summary}")
        except Exception as e:
            print(f"Ollama graph construction failed: {e}. Falling back to Gemini...")
            try:
                model = genai.GenerativeModel(self.gemini_model)
                response = model.generate_content(prompt)
                graph_summary = response.text
                self._update_task_state(task_id, result=f"{task['result']}\n\n### 🧬 Final Evidence Graph:\n{graph_summary}")
            except:
                pass
        except:
            pass

    def execute_step(self, task_id):
        task = self.get_task(task_id)
        if not task or task['status'] == 'COMPLETED' or task['status'] == 'CANCELLED':
            return task
            
        if task['hitl_pending']:
            return task

        subtasks = json.loads(task['subtasks'])
        current_step_idx = task['current_step']
        
        if current_step_idx >= len(subtasks):
            # Final Synthesis before completion
            self.construct_evidence_graph(task_id)
            self._update_task_state(task_id, status="COMPLETED")
            return self.get_task(task_id)
            
        current_subtask = subtasks[current_step_idx]
        
        # Check Dependency and modify action if needed
        action_query = current_subtask['action']
        if current_subtask.get('dependency') is not None:
             action_query = f"{action_query} (Context found so far: {task['result'][:1000]})"

        print(f"Co-Investigator executing step {current_step_idx + 1}: {action_query}")
        
        # EXECUTE ACTUAL RAG SUB-QUERY
        try:
            rag_response = self.rag.process_query(action_query)
            observation = f"Discovery: {rag_response['answer'][:1000]}"
            
            # Entity Extraction for Graph
            extract_prompt = f"Extract the top 3 biological entities from this text: {observation}. Output as comma separated list."
            try:
                ent_resp = ollama.generate(model=self.model, prompt=extract_prompt)
                new_ents = [e.strip() for e in ent_resp['response'].split(",")]
            except:
                model = genai.GenerativeModel(self.gemini_model)
                ent_resp = model.generate_content(extract_prompt)
                new_ents = [e.strip() for e in ent_resp.text.split(",")]
            
            for ent in new_ents:
                if ent not in self.evidence_graph:
                    self.evidence_graph.append(ent)
                    
        except Exception as e:
            observation = f"Step encountered a technical challenge: {e}"

        # EXPERT-IN-THE-LOOP CHECKPOINT: Pause on meaningful discovery
        should_pause = (current_step_idx == 0 and len(subtasks) > 1) or "verify" in action_query.lower()
        
        if should_pause:
            subtasks[current_step_idx]['status'] = 'COMPLETED'
            self._update_task_state(
                task_id, 
                hitl_pending=True, 
                subtasks=json.dumps(subtasks),
                current_step=current_step_idx + 1,
                result=f"{task['result']}\n\n### Step {current_step_idx+1} [Discovery]:\n{observation}\n\n**Expert Decision Needed**: Proceed to next linking step?"
            )
            return self.get_task(task_id)

        # Mark step complete
        subtasks[current_step_idx]['status'] = 'COMPLETED'
        
        # Move to next step
        self._update_task_state(
            task_id, 
            subtasks=json.dumps(subtasks), 
            current_step=current_step_idx + 1,
            result=f"{task['result']}\n\n### Step {current_step_idx+1} [Observation]:\n{observation}"
        )
        
        # Auto-execute next if no HITL
        return self.execute_step(task_id)

    def resolve_hitl(self, task_id, approved=True):
        task = self.get_task(task_id)
        if not task or not task['hitl_pending']:
            return
            
        subtasks = json.loads(task['subtasks'])
        current_step_idx = task['current_step']
        
        if approved:
            subtasks[current_step_idx]['status'] = 'COMPLETED'
            self._update_task_state(
                task_id, 
                subtasks=json.dumps(subtasks), 
                current_step=current_step_idx + 1,
                hitl_pending=False,
                result=f"{task['result']}\nUser approved continuing workflow."
            )
            return self.execute_step(task_id)
        else:
            self._update_task_state(task_id, status="CANCELLED", hitl_pending=False)
            return self.get_task(task_id)

    def _update_task_state(self, task_id, **kwargs):
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        set_clause = ", ".join([f"{k} = ?" for k in kwargs.keys()])
        values = list(kwargs.values()) + [task_id]
        
        cursor.execute(f"UPDATE tasks SET {set_clause} WHERE id = ?", values)
        conn.commit()
        conn.close()

agent = CoInvestigatorAgent()

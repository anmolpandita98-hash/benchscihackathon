import os
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from rag import get_rag_engine
from agent import agent

load_dotenv()

app = FastAPI(title="Biomedical Co-Investigator API")

# Mount static directory to serve frontend files
app.mount("/static", StaticFiles(directory="static/frontend"), name="static")

@app.get("/")
async def read_index():
    return FileResponse("static/frontend/index.html")

class QueryRequest(BaseModel):
    query: str

class TaskResponse(BaseModel):
    task_id: str

@app.post("/api/chat")
async def chat_endpoint(req: QueryRequest):
    rag = get_rag_engine()
    try:
        result = rag.process_query(req.query)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/agent/query")
async def create_agent_task(req: QueryRequest):
    try:
        task_id = agent.create_task(req.query)
        # Kick off the first step immediately
        agent.execute_step(task_id)
        return {"task_id": task_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/agent/task/{task_id}")
async def get_agent_task(task_id: str):
    task_data = agent.get_task(task_id)
    if not task_data:
        raise HTTPException(status_code=404, detail="Task not found")
    
    # We parse the subtasks JSON string for the frontend
    import json
    if isinstance(task_data['subtasks'], str):
        task_data['subtasks'] = json.loads(task_data['subtasks'])
    return task_data

@app.post("/api/agent/task/{task_id}/resolve")
async def resolve_hitl(task_id: str, approved: bool = True):
    try:
        agent.resolve_hitl(task_id, approved)
        return {"status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

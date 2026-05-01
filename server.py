import heapq
import json
import os
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional

from scheduler import MLDurationPredictor, MLPredictor, RewardSystem

# --- API ---
app = FastAPI()

ml_duration = MLDurationPredictor()
ml_priority = MLPredictor()
rewards = RewardSystem()

@app.get("/api/state")
def get_state():
    daily_schedule = []
    if os.path.exists("daily_schedule.json"):
        with open("daily_schedule.json", "r") as f:
            data = json.load(f)
            daily_schedule = [t for t in data if t["category"] not in ("FIXED", "REST", "BONUS")]
    
    return {
        "points": rewards.points,
        "review_tasks": daily_schedule
    }

class ReviewSubmission(BaseModel):
    task_name: str
    actual_duration: int
    completed: bool

@app.post("/api/review")
def review(submissions: List[ReviewSubmission]):
    for sub in submissions:
        if sub.completed:
            ml_duration.add_feedback(sub.task_name, sub.actual_duration)
            rewards.points += 5
    rewards.save()
    if os.path.exists("daily_schedule.json"):
        os.remove("daily_schedule.json")
    return {"points": rewards.points}

@app.post("/api/predict")
def predict_task(data: dict):
    name = data.get("name", "")
    default_d = data.get("default_duration", 30)
    dur = ml_duration.predict_duration(name, default_d)
    score = ml_priority.predict_score(name)
    return {"duration": dur, "priority_score": score}

@app.post("/api/feedback_priority")
def feedback_prio(data: dict):
    higher = data.get("higher")
    lower = data.get("lower")
    if higher and lower:
        ml_priority.add_feedback(higher, lower)
    return {"status": "ok"}

@app.post("/api/generate")
def generate(data: dict):
    tasks_input = data.get("tasks", [])
    purchases = data.get("purchases", [])
    
    heap = []
    priority_map = {"IU": 1, "INU": 2, "NIU": 3, "NINU": 4}
    
    for t in tasks_input:
        p = priority_map.get(t["category"], 4)
        heapq.heappush(heap, (p, t["priority_score"], t["name"], t["duration"], t["category"]))
        
    schedule = []
    today = datetime.now().strftime("%A")
    has_college = today not in ("Sunday", "Saturday")

    morning_start = 360    # 6:00 AM
    night_end = 1320       # 10:00 PM
    
    breakfast = (480, 530, "Breakfast", "REST") # 8:00 AM to 8:50 AM
    dinner = (1200, 1250, "Dinner", "REST")     # 8:00 PM to 8:50 PM
    
    college_block = [
        (540, 960, "College Time", "FIXED"),    # 9:00 AM to 4:00 PM
        (960, 1050, "Break Time", "REST")       # 4:00 PM to 5:30 PM
    ]
    
    if has_college:
        fixed_blocks = [breakfast] + college_block + [dinner]
    else:
        fixed_blocks = [breakfast, dinner]

    time = morning_start
    
    for f in fixed_blocks:
        fs, fe, fname, fcat = f
        
        while heap and time < fs:
            p, sub_p, name, dur, cat = heap[0]
            if time + dur > fs:
                break
                
            heapq.heappop(heap)
            schedule.append((time, time + dur, name, cat))
            time += dur
            
            # Insert 10 minute short break if time permits
            if time + 10 <= fs:
                schedule.append((time, time + 10, "Short Break", "REST"))
                time += 10
                
        # Append fixed block and jump time
        schedule.append((fs, fe, fname, fcat))
        time = max(time, fe)

    # Schedule remaining tasks after all fixed blocks until night_end
    while heap and time < night_end:
        p, sub_p, name, dur, cat = heap[0]
        if time + dur > night_end:
            break
            
        heapq.heappop(heap)
        schedule.append((time, time + dur, name, cat))
        time += dur
        
        if time + 10 <= night_end:
            schedule.append((time, time + 10, "Short Break", "REST"))
            time += 10

    # Add purchases logically to schedule (points deducted upon accept)
    for pur in purchases:
        cost = pur["duration"]
        name = pur["name"]
        schedule.append((time, time + cost, name, "BONUS"))
        time += cost

    return {"schedule": schedule, "points": rewards.points}

@app.post("/api/accept_schedule")
def accept_schedule(data: dict):
    schedule = data.get("schedule", [])
    purchases = data.get("purchases", [])
    
    # Deduct points
    for pur in purchases:
        cost = pur["duration"]
        if rewards.points >= cost:
            rewards.spend(cost)
            
    # Save daily schedule
    with open("daily_schedule.json", "w") as f:
        json.dump([
            {"name": t[2], "duration": t[1] - t[0], "category": t[3]} 
            for t in schedule if len(t) >= 4
        ], f, indent=4)
        
    return {"status": "ok", "points": rewards.points}

app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    import threading
    import uvicorn
    import webview
    import time

    def start_server():
        uvicorn.run(app, host="127.0.0.1", port=8000, log_level="error")

    # Start the fastAPI server in a background thread
    t = threading.Thread(target=start_server)
    t.daemon = True
    t.start()

    # Create a nice native desktop window to display the interface
    webview.create_window("B12 Scheduler", "http://127.0.0.1:8000", width=1200, height=800)
    webview.start()

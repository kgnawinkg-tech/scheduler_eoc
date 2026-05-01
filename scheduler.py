import heapq
import json
import os
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

class MLDurationPredictor:
    def __init__(self, filename="duration_history.json"):
        self.filename = filename
        self.history = []
        self.vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4))
        self.model = Ridge()
        self.is_trained = False
        self.load()
        self.train()

    def load(self):
        if os.path.exists(self.filename):
            try:
                with open(self.filename, "r") as f:
                    self.history = json.load(f)
            except Exception:
                pass

    def save(self):
        with open(self.filename, "w") as f:
            json.dump(self.history, f, indent=4)

    def train(self):
        if len(self.history) < 2:
            self.is_trained = False
            return
        texts = [item["name"] for item in self.history]
        durations = [item["duration"] for item in self.history]
        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, durations)
        self.is_trained = True

    def predict_duration(self, task_name, default_duration):
        if not self.is_trained:
            return default_duration
        X = self.vectorizer.transform([task_name])
        predicted = int(self.model.predict(X)[0])
        return max(10, min(predicted, 600))

    def add_feedback(self, task_name, actual_duration):
        self.history.append({"name": task_name, "duration": actual_duration})
        if len(self.history) > 200:
            self.history = self.history[-200:]
        self.save()
        self.train()

class MLPredictor:
    def __init__(self, filename="task_history.json"):
        self.filename = filename
        self.history = []
        self.vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4))
        self.model = Ridge()
        self.is_trained = False
        self.load()
        self.train()

    def load(self):
        if os.path.exists(self.filename):
            try:
                with open(self.filename, "r") as f:
                    self.history = json.load(f)
            except Exception:
                pass

    def save(self):
        with open(self.filename, "w") as f:
            json.dump(self.history, f, indent=4)

    def train(self):
        if len(self.history) < 2:
            self.is_trained = False
            return
        texts = [item["name"] for item in self.history]
        scores = [item["score"] for item in self.history]
        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, scores)
        self.is_trained = True

    def predict_score(self, task_name):
        if not self.is_trained:
            return 0.5
        X = self.vectorizer.transform([task_name])
        return float(self.model.predict(X)[0])

    def add_feedback(self, higher_prio_task, lower_prio_task):
        self.history.append({"name": higher_prio_task, "score": 0.1})
        self.history.append({"name": lower_prio_task, "score": 0.9})
        if len(self.history) > 200:
            self.history = self.history[-200:]
        self.save()
        self.train()

# ---------------- REWARD SYSTEM ----------------
class RewardSystem:
    def __init__(self, filename="rewards.json"):
        self.filename = filename
        self.points = 0

        if os.path.exists(filename):
            with open(filename, "r") as f:
                data = json.load(f)
                self.points = data.get("points", 0)

    def save(self):
        with open(self.filename, "w") as f:
            json.dump({"points": self.points}, f)

    def add_bonus(self, tasks):
        bonus = 15 + tasks * 5
        self.points += bonus
        self.save()
        return bonus

    def spend(self, amount):
        if self.points >= amount:
            self.points -= amount
            self.save()
            return True
        return False


# ---------------- SCHEDULER ----------------
class Scheduler:
    def __init__(self):
        self.tasks = []
        self.rewards = RewardSystem()
        self.predictor = MLPredictor()
        self.duration_predictor = MLDurationPredictor()

    def add_task(self, name, category):
        priority = {"IU": 1, "INU": 2, "NIU": 3, "NINU": 4}
        duration = {"IU": 120, "INU": 90, "NIU": 45, "NINU": 30}

        p = priority.get(category, 4)
        d = duration.get(category, 30)

        # Override with ML duration if available
        d = self.duration_predictor.predict_duration(name, d)

        sub_p = self.predictor.predict_score(name)
        new_task = (p, sub_p, name, d, category)

        # Handle conflict for all categories
        same_category_tasks = [t for t in self.tasks if t[4] == category]

        if same_category_tasks:
            same_category_tasks.sort(key=lambda x: (x[0], x[1]))
            print(f"\n⚠ You already have tasks in the '{category}' category:")
            for i, t in enumerate(same_category_tasks):
                print(f"{i + 1}. {t[2]} (ML Priority Score: {t[1]:.2f})")

            print(f"{len(same_category_tasks) + 1}. {name} (new, ML Priority Score: {sub_p:.2f})")

            ans = input(f"\nML suggests a priority score for the new task. Is '{name}' MORE important than '{same_category_tasks[0][2]}'? (y/n, or press Enter to trust ML): ").strip().lower()

            if ans == 'y':
                self.predictor.add_feedback(name, same_category_tasks[0][2])
                sub_p = self.predictor.predict_score(name) - 0.1
                new_task = (p, sub_p, name, d, category)
            elif ans == 'n':
                self.predictor.add_feedback(same_category_tasks[0][2], name)
                sub_p = self.predictor.predict_score(name) + 0.1
                new_task = (p, sub_p, name, d, category)

            # Replace the old tasks with the updated list that includes the new task
            same_category_tasks.append(new_task)
            same_category_tasks.sort(key=lambda x: (x[0], x[1]))
            self.tasks = [t for t in self.tasks if t[4] != category] + same_category_tasks
            return

        # If no conflict, just add the task
        self.tasks.append(new_task)

    def generate(self, purchases=None):
        if purchases is None:
            purchases = []
            
        today = datetime.now().strftime("%A")

        # -------- SATURDAY CHECK --------
        has_college = True
        if today == "Sunday":
            has_college = False
        elif today == "Saturday":
            ans = input("Do you have college today? (y/n): ")
            if ans.lower() != "y":
                has_college = False

        # Convert to heap
        heap = []
        for t in self.tasks:
            heapq.heappush(heap, t)

        schedule = []

        # Time settings
        morning_start = 360    # 6:00 AM
        college_start = 540    # 9:00 AM
        college_end = 960      # 4:00 PM
        break_end = 1050       # 5:30 PM
        night_end = 1320       # 10:00 PM

        time = morning_start

        # -------- MORNING --------
        while heap and time < college_start:
            task_tuple = heapq.heappop(heap)
            p, sub_p, name, dur, cat = task_tuple

            if time + dur > college_start:
                heapq.heappush(heap, task_tuple)
                break

            schedule.append((time, time + dur, name, cat))
            time += dur

        # -------- COLLEGE --------
        if has_college:
            schedule.append((college_start, college_end, "College Time", "FIXED"))
            time = college_end

            # -------- BREAK --------
            schedule.append((college_end, break_end, "Break Time", "REST"))
            time = break_end
        else:
            time = college_start

        # -------- EVENING --------
        while heap:
            task_tuple = heapq.heappop(heap)
            p, sub_p, name, dur, cat = task_tuple

            schedule.append((time, time + dur, name, cat))
            time += dur

        # -------- BONUS --------
        for name, dur in purchases:
            schedule.append((time, time + dur, name, "BONUS"))
            time += dur

        # Save to daily_schedule.json for tomorrow
        with open("daily_schedule.json", "w") as f:
            json.dump([
                {"name": cat_name, "duration": e - s, "category": cat_tag} 
                for s, e, cat_name, cat_tag in schedule
            ], f, indent=4)

        return schedule


# ---------------- MAIN PROGRAM ----------------
if __name__ == "__main__":
    scheduler = Scheduler()

    print("--- STREAK TRACKER ---")
    if os.path.exists("daily_schedule.json"):
        try:
            with open("daily_schedule.json", "r") as f:
                yesterday_schedule = json.load(f)
            
            # Only review tasks that are not FIXED, REST, or BONUS
            review_tasks = [t for t in yesterday_schedule if t["category"] not in ("FIXED", "REST", "BONUS")]
            
            if review_tasks:
                print("Time to review yesterday's tasks!")
                completed_count = 0
                for t in review_tasks:
                    ans = input(f"Did you complete '{t['name']}'? (y/n): ").strip().lower()
                    if ans == 'y':
                        completed_count += 1
                        dur_ans = input(f"How many minutes did it actually take? (Default was {t['duration']} mins, press Enter to keep default): ").strip()
                        if dur_ans.isdigit():
                            actual_dur = int(dur_ans)
                        else:
                            actual_dur = t["duration"]
                        
                        scheduler.duration_predictor.add_feedback(t['name'], actual_dur)
                        scheduler.rewards.points += 5
                
                scheduler.rewards.save()
                print(f"You completed {completed_count} tasks! (+{completed_count * 5} points)")
            os.remove("daily_schedule.json")
        except Exception as e:
            print(f"Could not load yesterday's schedule: {e}")
    else:
        print("No previous schedule found. Off to a fresh start!")

    print("\nCurrent bank:", scheduler.rewards.points)

    purchases = []
    if scheduler.rewards.points > 0:
        print("\n--- RELAXATION STORE ---")
        print(f"Your points: {scheduler.rewards.points}")
        print("0. No thanks / Exit Store")
        STORE_ITEMS = [
            ("Quick Nap", 20),
            ("Scroll Reels/YouTube Shorts", 30),
            ("Watch Anime/Web Series Episode", 40),
            ("Go out for Chai / Snacks", 45),
            ("Play Video Games / BGMI", 60),
            ("Spend time with Family", 60),
            ("Watch a Movie", 150)
        ]
        for idx, (item, cost) in enumerate(STORE_ITEMS, 1):
            print(f"{idx}. {item} ({cost} pts/mins)")
        
        while True:
            if scheduler.rewards.points <= 0:
                print("Out of points! Exiting store...")
                break
                
            choice = input(f"\nSelect an item (0 to exit) [Points: {scheduler.rewards.points}]: ")
            if not choice.isdigit():
                print("Please enter a valid number.")
                continue
            choice = int(choice)
            
            if choice == 0:
                break
            elif 1 <= choice <= len(STORE_ITEMS):
                item, cost = STORE_ITEMS[choice - 1]
                if scheduler.rewards.points >= cost:
                    scheduler.rewards.spend(cost)
                    purchases.append((item, cost))
                    print(f"Bought '{item}'! Remaining points: {scheduler.rewards.points}")
                else:
                    print("Not enough points for that!")
            else:
                print("Invalid choice.")

    n = int(input("\nNumber of tasks today: "))

    for i in range(n):
        name = input("Task name: ")
        cat = input("Category (IU/INU/NIU/NINU): ")
        scheduler.add_task(name, cat)

    plan = scheduler.generate(purchases)

    print("\n--- SCHEDULE ---")
    for s, e, t, c in plan:
        print(f"{s//60:02d}:{s%60:02d} - {e//60:02d}:{e%60:02d} | {t} | {c}")

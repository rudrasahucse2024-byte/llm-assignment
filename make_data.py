"""Synthetic dataset: plain-English reminder requests -> fixed JSON."""
import json, random
random.seed(42)

ACTIONS = {
    "create": ["Remind me to {item} {time}", "Set a reminder to {item} {time}",
               "Please remind me to {item} {time}", "Don't let me forget to {item} {time}"],
    "cancel": ["Cancel my reminder to {item}", "Delete the reminder about {item}",
               "Forget the reminder to {item}"],
}
ITEMS = ["call mom", "pay rent", "submit the report", "water the plants", "book flights",
         "renew passport", "buy milk", "email the landlord", "back up my laptop",
         "take out the trash", "book a dentist visit", "review the pull request",
         "send the invoice", "feed the cat", "charge the camera"]
TIMES = ["tomorrow at 9am", "tonight at 8pm", "on Friday at 5pm", "next Monday at 10am",
         "in the morning", "at noon", "on the 1st of next month", "this weekend"]
PRIORITIES = {"high": ["urgent", "important", "high priority"], "low": ["whenever", "low priority"]}

def make_example():
    action = random.choices(["create", "cancel"], weights=[0.75, 0.25])[0]
    item = random.choice(ITEMS)
    time = random.choice(TIMES) if action == "create" else None
    priority = "normal"
    text = random.choice(ACTIONS[action]).format(item=item, time=time or "").strip()
    if action == "create" and random.random() < 0.4:
        priority = random.choice(list(PRIORITIES))
        text += f" ({random.choice(PRIORITIES[priority])})"
    target = {"action": action, "item": item, "time": time, "priority": priority}
    return {"prompt": text, "target": json.dumps(target)}

def build(n, seen):
    out = []
    while len(out) < n:
        ex = make_example()
        if ex["prompt"] not in seen:
            seen.add(ex["prompt"]); out.append(ex)
    return out

if __name__ == "__main__":
    seen = set()
    test = build(100, seen)
    train = build(500, seen)
    for name, data in [("train", train), ("test", test)]:
        with open(f"{name}.jsonl", "w") as f:
            for ex in data:
                f.write(json.dumps(ex) + "\n")
    print(len(train), "train,", len(test), "test")

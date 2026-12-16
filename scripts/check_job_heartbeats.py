import re

with open('hvla/orchestrate/jobs.py', 'r', encoding='utf-8') as f:
    text = f.read()

# find all job definitions
for line in text.splitlines():
    if 'jobs.append(dict(name=' in line or 'dict(name=' in line:
        name_match = re.search(r'name=([^,]+)', line)
        if name_match:
            name_expr = name_match.group(1).strip()
            print("Job:", name_expr, "| has heartbeat:", "heartbeat" in line)

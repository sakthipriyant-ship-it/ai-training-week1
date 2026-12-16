import json
import urllib.request
import importlib

api = importlib.import_module("1w4Day5Task2")

with open("golden_resumes.json", "r") as file:
    resumes = json.load(file)

URL = "http://localhost:11434/api/chat"

prompt_v1 = "Extract the skills from the resume. Return JSON with a skills list."

prompt_v2 = """
Extract all technical skills explicitly mentioned in the resume.

Return only JSON in this exact format:
{"skills": ["skill1", "skill2"]}

Rules:
- Always use the key "skills".
- Skills must be a list of strings.
- Do not invent skills.
- Preserve the original skill names.
- Return {"skills": []} if no skills are found.
"""

job = "Required skills: Python, SQL, FastAPI and Git."


def extract_skills(resume, prompt):
    data = {
        "model": "mistral",
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": resume}
        ],
        "format": "json",
        "stream": False,
        "options": {"temperature": 0}
    }

    request = urllib.request.Request(
        URL,
        data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"}
    )

    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.loads(response.read())

    try:
        output = json.loads(result["message"]["content"])

        if not isinstance(output, dict):
            print("Invalid extraction response:", output)
            return []

        skills = output.get("skills")

        if not isinstance(skills, list):
            print("Invalid extraction response:", output)
            return []

        if not all(isinstance(skill, str) for skill in skills):
            print("Invalid skills list:", skills)
            return []

        return skills

    except (ValueError, KeyError, TypeError):
        print("Invalid JSON response")
        return []


def evaluate(prompt):
    tp = 0
    fp = 0
    fn = 0
    correct = 0

    for i, item in enumerate(resumes, 1):

        expected = {
            skill.lower().strip()
            for skill in item["expected_skills"]
        }

        predicted = {
            skill.lower().strip()
            for skill in extract_skills(item["resume"], prompt)
        }

        tp += len(expected & predicted)
        fp += len(predicted - expected)
        fn += len(expected - predicted)

        if expected == predicted:
            correct += 1

        print(f"\nResume {i}")
        print("Expected:", sorted(expected))
        print("Extracted:", sorted(predicted))
        print("Missing:", sorted(expected - predicted))
        print("Extra:", sorted(predicted - expected))

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    accuracy = correct / len(resumes)

    print(f"\nPrecision: {precision:.2f}")
    print(f"Recall: {recall:.2f}")
    print(f"Extraction Accuracy: {accuracy:.2f}")

    return precision, recall, accuracy


print("BEFORE PROMPT IMPROVEMENT")

before = evaluate(prompt_v1)

print("\nAFTER PROMPT IMPROVEMENT")

after = evaluate(prompt_v2)

print("\nPROMPT COMPARISON")

print(f"Precision: {before[0]:.2f} -> {after[0]:.2f}")
print(f"Recall: {before[1]:.2f} -> {after[1]:.2f}")
print(f"Extraction Accuracy: {before[2]:.2f} -> {after[2]:.2f}")

print("\nSCORE CONSISTENCY")

differences = []

for i, item in enumerate(resumes, 1):

    first = api.analyze_resume(item["resume"], job)
    second = api.analyze_resume(item["resume"], job)

    score1 = first["score"]
    score2 = second["score"]

    difference = abs(score1 - score2)
    differences.append(difference)

    print(f"Resume {i}: Run 1 = {score1}, Run 2 = {score2}")
    print(f"Score Difference: {difference}")

average = sum(differences) / len(differences)

print(f"\nAverage Score Difference: {average:.2f}")
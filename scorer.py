# scorer.py
import re

def extract_skills_from_text(text, skill_list):
    text_lower = text.lower()
    found_skills = []
    for skill in skill_list:
        if skill.lower() in text_lower:
            found_skills.append(skill)
    return sorted(list(set(found_skills)))

def extract_experience_years(text):
    matches = re.findall(r'(\d+)\+?\s+years?', text.lower())
    if matches:
        return max([int(x) for x in matches])
    return 0

def score_section(found_count, total_count):
    if total_count == 0:
        return 0
    return round((found_count / total_count) * 100, 2)

def calculate_section_scores(resume_text, job_description):
    skill_keywords = [
        "python", "java", "sql", "machine learning", "deep learning",
        "nlp", "tensorflow", "pytorch", "fastapi", "flask", "docker",
        "aws", "git", "linux", "streamlit", "chroma", "rag", "llm"
    ]

    project_keywords = [
        "project", "internship", "resume matcher", "chatbot",
        "rag", "llm", "api", "dashboard", "streamlit"
    ]

    education_keywords = [
        "b.tech", "btech", "m.tech", "mtech", "bachelor", "master",
        "computer science", "cse", "ai", "data science"
    ]

    jd_skills = extract_skills_from_text(job_description, skill_keywords)
    resume_skills = extract_skills_from_text(resume_text, skill_keywords)

    matched_skills = [s for s in jd_skills if s in resume_skills]
    missing_skills = [s for s in jd_skills if s not in resume_skills]

    skills_score = score_section(len(matched_skills), len(jd_skills)) if jd_skills else 0

    jd_projects = extract_skills_from_text(job_description, project_keywords)
    resume_projects = extract_skills_from_text(resume_text, project_keywords)
    matched_projects = [p for p in jd_projects if p in resume_projects]
    projects_score = score_section(len(matched_projects), len(jd_projects)) if jd_projects else 50

    jd_education = extract_skills_from_text(job_description, education_keywords)
    resume_education = extract_skills_from_text(resume_text, education_keywords)
    matched_education = [e for e in jd_education if e in resume_education]
    education_score = score_section(len(matched_education), len(jd_education)) if jd_education else 50

    jd_exp = extract_experience_years(job_description)
    resume_exp = extract_experience_years(resume_text)

    if jd_exp == 0:
        experience_score = 50
    elif resume_exp >= jd_exp:
        experience_score = 100
    else:
        experience_score = round((resume_exp / jd_exp) * 100, 2)

    overall_score = round(
        (skills_score * 0.45) +
        (experience_score * 0.25) +
        (projects_score * 0.15) +
        (education_score * 0.15), 2
    )

    return {
        "overall_score": overall_score,
        "skills_score": skills_score,
        "experience_score": experience_score,
        "projects_score": projects_score,
        "education_score": education_score,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "jd_skills": jd_skills,
        "resume_skills": resume_skills,
        "resume_exp": resume_exp,
        "jd_exp": jd_exp
    }

def calculate_match_score(resume_text, job_description):
    result = calculate_section_scores(resume_text, job_description)
    return result["overall_score"]
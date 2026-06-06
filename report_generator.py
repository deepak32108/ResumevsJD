import pandas as pd
from fpdf import FPDF

def generate_csv_data(scores):
    df = pd.DataFrame([
        ["Overall Score", scores["overall_score"]],
        ["Skills Score", scores["skills_score"]],
        ["Experience Score", scores["experience_score"]],
        ["Projects Score", scores["projects_score"]],
        ["Education Score", scores["education_score"]],
        ["Matched Skills", ", ".join(scores["matched_skills"])],
        ["Missing Skills", ", ".join(scores["missing_skills"])],
        ["Resume Experience", scores["resume_exp"]],
        ["JD Experience", scores["jd_exp"]],
    ], columns=["Metric", "Value"])
    return df

def create_pdf_report(scores, analysis_text, output_file="match_report.pdf"):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(200, 10, txt="Resume Match Report", ln=True, align="C")

    pdf.set_font("Arial", "", 12)
    pdf.ln(5)
    pdf.cell(200, 10, txt=f"Overall Score: {scores['overall_score']}%", ln=True)
    pdf.cell(200, 10, txt=f"Skills Score: {scores['skills_score']}%", ln=True)
    pdf.cell(200, 10, txt=f"Experience Score: {scores['experience_score']}%", ln=True)
    pdf.cell(200, 10, txt=f"Projects Score: {scores['projects_score']}%", ln=True)
    pdf.cell(200, 10, txt=f"Education Score: {scores['education_score']}%", ln=True)

    pdf.ln(5)
    pdf.multi_cell(0, 10, txt=f"Matched Skills: {', '.join(scores['matched_skills'])}")
    pdf.multi_cell(0, 10, txt=f"Missing Skills: {', '.join(scores['missing_skills'])}")

    pdf.ln(5)
    safe_text = analysis_text.encode("latin-1", "replace").decode("latin-1")
    pdf.multi_cell(0, 8, txt=f"AI Analysis:\n{safe_text}")

    pdf.output(output_file)
    return output_file
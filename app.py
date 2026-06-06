import streamlit as st
from parser import extract_text_from_pdf
from chunker import chunk_text
from vector_store import store_resume_chunks, get_all_chunks
from advanced_retrieval import advanced_retrieval_pipeline
from scorer import calculate_section_scores
from llm_helper import generate_analysis
from charts import create_radar_chart
from report_generator import generate_csv_data, create_pdf_report

st.set_page_config(page_title="Resume JD Matcher Pro", layout="wide")

st.title("Resume vs Job Description Matcher")
st.markdown("**Week 2: Advanced Scoring + Visualization**")

with st.sidebar:
    st.header("Settings")
    retrieval_method = st.selectbox(
        "Retrieval Method",
        ["hybrid_rerank", "hybrid", "semantic", "bm25"]
    )
    top_k = st.slider("Chunks to retrieve", 1, 10, 3)
    use_ai = st.checkbox("Enable AI Analysis", value=False)

uploaded_resume = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
job_description = st.text_area("Paste Job Description", height=250)

if st.button("Analyze Match"):
    if uploaded_resume and job_description.strip():
        with st.spinner("Processing resume and job description..."):
            resume_text = extract_text_from_pdf(uploaded_resume)
            chunks = chunk_text(resume_text)

            store_resume_chunks(chunks)
            all_chunks = get_all_chunks()

            retrieved_results = advanced_retrieval_pipeline(
                job_description,
                all_chunks,
                top_k=top_k,
                method=retrieval_method
            )

            scores = calculate_section_scores(resume_text, job_description)
            retrieved_chunks = [r["chunk"] for r in retrieved_results]

        st.subheader("Overall Score")
        st.metric("Resume Match", f"{scores['overall_score']}%")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Skills", f"{scores['skills_score']}%")
        c2.metric("Experience", f"{scores['experience_score']}%")
        c3.metric("Projects", f"{scores['projects_score']}%")
        c4.metric("Education", f"{scores['education_score']}%")

        st.subheader("Radar Chart")
        fig = create_radar_chart(scores)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Matched Skills")
        if scores["matched_skills"]:
            st.write(scores["matched_skills"])
        else:
            st.info("No matched skills found.")

        st.subheader("Missing Skills")
        if scores["missing_skills"]:
            st.write(scores["missing_skills"])
        else:
            st.success("No missing skills found.")

        st.subheader("Experience Match")
        st.write(f"Resume Experience: {scores['resume_exp']} years")
        st.write(f"Job Description Experience Required: {scores['jd_exp']} years")

        st.subheader("Retrieved Evidence")
        if retrieved_results:
            for i, result in enumerate(retrieved_results, 1):
                with st.expander(f"Chunk {i}"):
                    st.write(result["chunk"])
                    if "score" in result:
                        st.caption(f"Score: {result['score']}")
        else:
            st.warning("No relevant chunks retrieved.")

        st.subheader("AI Analysis")
        if use_ai:
            with st.spinner("Generating AI analysis..."):
                analysis = generate_analysis(
                    job_description,
                    retrieved_chunks,
                    scores["overall_score"]
                )

            if (
                analysis.startswith("Ollama error")
                or analysis.startswith("Error")
                or analysis.startswith("Unexpected response")
            ):
                st.error(analysis)
            else:
                st.write(analysis)
        else:
            analysis = "AI analysis skipped by user."
            st.info("AI analysis skipped. Enable the checkbox in the sidebar to run local LLM analysis.")

        st.subheader("Download Reports")

        csv_df = generate_csv_data(scores)
        csv_data = csv_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download CSV Report",
            data=csv_data,
            file_name="resume_match_report.csv",
            mime="text/csv"
        )

        pdf_file = create_pdf_report(scores, analysis)
        with open(pdf_file, "rb") as f:
            st.download_button(
                label="Download PDF Report",
                data=f,
                file_name="resume_match_report.pdf",
                mime="application/pdf"
            )
    else:
        st.warning("Please upload a resume and paste a job description.")
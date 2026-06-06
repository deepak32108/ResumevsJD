import requests
from requests.exceptions import ReadTimeout, ConnectTimeout, ConnectionError, RequestException

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
OLLAMA_MODEL = "tinyllama"
def generate_analysis(job_description, retrieved_chunks, match_score):
    job_text = (job_description or "")[:1200]
    context = "\n\n".join(retrieved_chunks[:2])[:1500]

    prompt = f"""
You are a resume-job description matching assistant.

Job Description:
{job_text}

Retrieved Resume Evidence:
{context}

Match Score: {match_score}%

Return only these sections:
1. Short Match Summary
2. Matched Skills
3. Missing Skills
4. 3 Resume Improvement Suggestions

Keep the answer concise and based only on the retrieved resume evidence.
"""

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False
    }

    try:
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=(10, 300)
        )

        response.raise_for_status()
        data = response.json()

        if "response" in data and data["response"].strip():
            return data["response"].strip()

        if "error" in data:
            return f"Ollama error: {data['error']}"

        return f"Unexpected response: {data}"

    except ConnectTimeout:
        return "Error: Could not connect to Ollama in time. Make sure Ollama is running."

    except ReadTimeout:
        return "Error: Ollama took too long to respond. Try a smaller prompt or disable AI Analysis."

    except ConnectionError:
        return "Error: Could not connect to Ollama at 127.0.0.1:11434. Start Ollama first."

    except RequestException as e:
        return f"Error generating analysis: {e}"

    except Exception as e:
        return f"Unexpected error: {e}"
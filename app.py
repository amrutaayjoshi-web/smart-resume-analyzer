from flask import Flask, render_template, request, session
import os
import io
import re
import logging

from dotenv import load_dotenv
from werkzeug.utils import secure_filename
from pypdf import PdfReader
from docx import Document
from google import genai

# --------------------------------------------------
# ENVIRONMENT AND GEMINI CONFIGURATION
# --------------------------------------------------
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = "gemini-3.5-flash-lite"

client = None
if API_KEY:
    try:
        client = genai.Client(api_key=API_KEY)
    except Exception:
        logging.exception("Gemini client initialization failed")

app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv(
    "FLASK_SECRET_KEY", "resume_ai_secret"
)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = {"pdf", "docx"}

# --------------------------------------------------
# SKILLS DATABASE
# --------------------------------------------------
SKILLS = [
    "Python", "Java", "JavaScript", "C", "C++", "HTML", "CSS",
    "React", "Angular", "Node.js", "Flask", "Django", "SQL",
    "MySQL", "MongoDB", "Machine Learning", "Deep Learning",
    "Artificial Intelligence", "Data Analysis", "Data Science",
    "Excel", "Power BI", "Tableau", "AWS", "Azure", "Docker",
    "Git", "GitHub", "Communication", "Leadership",
    "Problem Solving", "Teamwork", "Project Management",
    "PHP", "Linux", "Cloud Computing", "Cybersecurity"
]

SECTION_KEYWORDS = {
    "Education": ["education", "academic", "qualification"],
    "Experience": ["experience", "employment", "work history"],
    "Projects": ["projects", "personal projects", "academic projects"],
    "Skills": ["skills", "technical skills", "core competencies"],
    "Certifications": ["certifications", "certificates", "licenses"],
    "Summary": ["summary", "objective", "profile"]
}

ACTION_VERBS = [
    "developed", "created", "designed", "managed", "implemented",
    "built", "improved", "analyzed", "achieved", "led", "organized",
    "optimized", "delivered", "automated", "coordinated"
]

SKILL_LEARNING = {
    "Python": "Learn Python basics, functions, OOP and practical projects.",
    "Java": "Practice Java fundamentals, OOP and data structures.",
    "JavaScript": "Learn JavaScript ES6, DOM manipulation and events.",
    "HTML": "Learn semantic HTML and webpage structure.",
    "CSS": "Practice CSS layouts, Flexbox, Grid and responsive design.",
    "React": "Learn React components, hooks and state management.",
    "Flask": "Build Python web applications using Flask and Jinja2.",
    "Django": "Learn Django models, views, templates and REST APIs.",
    "SQL": "Practice SQL queries, joins and database management.",
    "MySQL": "Learn MySQL database design and CRUD operations.",
    "Git": "Practice Git commands, commits and branching.",
    "GitHub": "Create repositories and upload projects to GitHub.",
    "Communication": "Improve communication through presentations and teamwork.",
    "Teamwork": "Participate in collaborative projects.",
    "Problem Solving": "Practice coding challenges and logical problems.",
    "Machine Learning": "Learn Python, data preprocessing and ML algorithms.",
    "Data Analysis": "Practice data analysis using Python and Excel.",
    "Excel": "Learn formulas, charts, pivot tables and data analysis.",
    "AWS": "Learn cloud fundamentals and basic AWS services.",
    "Docker": "Learn containers, Dockerfiles and deployment.",
    "Node.js": "Learn server-side JavaScript and Express.",
    "MongoDB": "Practice NoSQL database operations.",
    "Power BI": "Learn dashboards, data modelling and DAX.",
    "Leadership": "Develop planning, decision-making and team management skills.",
    "C": "Practice C programming, pointers and data structures.",
    "C++": "Learn OOP, STL and problem-solving in C++.",
    "Angular": "Learn components, services and TypeScript.",
    "PHP": "Learn PHP fundamentals and database integration.",
    "Linux": "Practice Linux commands and shell basics.",
    "Cybersecurity": "Learn networking, security fundamentals and safe practices.",
    "Cloud Computing": "Understand cloud services and deployment basics.",
    "Artificial Intelligence": "Learn AI fundamentals and practical applications.",
    "Deep Learning": "Study neural networks and deep learning frameworks.",
    "Data Science": "Practice statistics, Python and data visualization.",
    "Tableau": "Create dashboards and interactive visualizations.",
    "Azure": "Learn Microsoft Azure cloud fundamentals.",
    "Project Management": "Learn project planning and task management."
}

JOB_ROLES = {
    "Python Developer": ["Python", "Flask", "Django", "SQL", "Git"],
    "Web Developer": ["HTML", "CSS", "JavaScript", "React", "Node.js", "Git"],
    "Data Analyst": ["Python", "SQL", "Excel", "Power BI", "Tableau", "Data Analysis"],
    "Machine Learning Engineer": ["Python", "Machine Learning", "Deep Learning", "Data Science", "SQL"],
    "Frontend Developer": ["HTML", "CSS", "JavaScript", "React", "Angular"],
    "Backend Developer": ["Python", "Java", "Node.js", "SQL", "MongoDB", "Flask"],
    "Cloud Engineer": ["AWS", "Azure", "Docker", "Linux", "Cloud Computing"],
    "Cybersecurity Analyst": ["Cybersecurity", "Linux", "Python", "Git"],
    "Java Developer": ["Java", "SQL", "MySQL", "Git", "Problem Solving"]
}


# --------------------------------------------------
# SKILL DETECTION AND JOB RECOMMENDATIONS
# --------------------------------------------------
def detect_skills(text):
    lower_text = text.lower()
    detected_skills = []

    for skill in SKILLS:
        pattern = (
            r"(?<![a-z0-9])"
            + re.escape(skill.lower())
            + r"(?![a-z0-9])"
        )
        if re.search(pattern, lower_text):
            detected_skills.append(skill)

    return detected_skills


def get_job_recommendations(resume_skills):
    recommendations = []

    for job_title, required_skills in JOB_ROLES.items():
        matched = [
            skill for skill in required_skills
            if skill in resume_skills
        ]
        missing = [
            skill for skill in required_skills
            if skill not in resume_skills
        ]

        percentage = round(
            len(matched) / len(required_skills) * 100
        )

        if percentage > 0:
            recommendations.append({
                "title": job_title,
                "percentage": percentage,
                "matched_skills": matched,
                "missing_skills": missing,
                "total_skills": len(required_skills)
            })

    recommendations.sort(
        key=lambda item: item["percentage"],
        reverse=True
    )
    return recommendations[:5]


# --------------------------------------------------
# GEMINI HELPER
# --------------------------------------------------
def gemini_generate(prompt, purpose):
    if not API_KEY or client is None:
        return (
            "Gemini configuration error: GEMINI_API_KEY was not found "
            "or the Gemini client could not be initialized. "
            "Check your .env file."
        )

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )

        answer = getattr(response, "text", None)

        if answer and answer.strip():
            return answer.strip()

        return (
            "Gemini returned an empty response. Please try again. "
            "Check your API project and model access."
        )

    except Exception as error:
        app.logger.exception("Gemini %s request failed", purpose)

        safe_message = (
            str(error).replace(API_KEY, "[API KEY HIDDEN]")
            if API_KEY else str(error)
        )

        return (
            f"Gemini API Error ({type(error).__name__}): "
            f"{safe_message}\n\n"
            "Check the Flask terminal for complete error details. "
            "Do not share your API key."
        )


def get_gemini_feedback(resume_text):
    prompt = f"""
You are an expert Resume Analyzer, ATS specialist and Career Advisor.
Analyze the actual resume content below.

Use these headings:
1. Overall Resume Quality
2. Key Strengths
3. Weaknesses
4. Missing Important Information
5. ATS Optimization Suggestions
6. Skills Improvement Suggestions
7. Project and Experience Feedback
8. Final Recommendations

Instructions:
- Give specific feedback based on the actual resume.
- Do not invent qualifications, skills, projects or experience.
- Mention positive and negative points.
- Suggest realistic improvements.
- If information is missing, clearly mention it.
- Use simple professional English.
- Do not assume missing work experience is always a problem for a fresher.

RESUME CONTENT:
{resume_text}
"""
    return gemini_generate(prompt, "resume analysis")


def get_gemini_job_feedback(
    resume_skills,
    job_description,
    matched_skills,
    missing_skills
):
    prompt = f"""
You are an expert Career Advisor, ATS Specialist and Job Matching Specialist.

CANDIDATE RESUME SKILLS:
{", ".join(resume_skills) if resume_skills else "None detected"}

JOB DESCRIPTION:
{job_description}

MATCHED SKILLS:
{", ".join(matched_skills) if matched_skills else "None"}

MISSING SKILLS:
{", ".join(missing_skills) if missing_skills else "None"}

Provide personalized feedback using these headings:
1. Overall Job Compatibility Analysis
2. Matched Skills Analysis
3. Missing Skills Priority
4. Job-Specific Resume Improvement Suggestions
5. Technical Interview Preparation
6. Skills Development Recommendations
7. Final Career Recommendation

Do not invent qualifications, skills or experience.
Prioritize important missing skills. Suggest practical improvements.
Do not guarantee job selection. Do not treat unrecognized skills as confirmed missing skills.
Use simple professional English.
"""
    return gemini_generate(prompt, "job matching")


# --------------------------------------------------
# FILE VALIDATION AND TEXT EXTRACTION
# --------------------------------------------------
def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def extract_pdf_text(file):
    pdf = PdfReader(file)

    if pdf.is_encrypted:
        raise ValueError(
            "Password-protected PDF is not supported."
        )

    pages_text = []

    for page in pdf.pages:
        pages_text.append(page.extract_text() or "")

    return "\n".join(pages_text).strip()


def extract_docx_text(file):
    document = Document(file)
    content = []

    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            content.append(paragraph.text)

    for table in document.tables:
        for row in table.rows:
            content.append(
                " | ".join(cell.text.strip() for cell in row.cells)
            )

    return "\n".join(content).strip()


# --------------------------------------------------
# PYTHON RESUME ANALYSIS
# --------------------------------------------------
def analyze_resume(text):
    lower_text = text.lower()
    detected_skills = detect_skills(text)

    found_sections = []

    for section, keywords in SECTION_KEYWORDS.items():
        if any(keyword in lower_text for keyword in keywords):
            found_sections.append(section)

    missing_sections = [
        section for section in SECTION_KEYWORDS
        if section not in found_sections
    ]

    has_email = bool(
        re.search(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}", text)
    )

    has_phone = bool(
        re.search(r"(\+?\d[\d\s().-]{7,}\d)", text)
    )

    action_count = sum(
        len(re.findall(r"\b" + re.escape(verb) + r"\b", lower_text))
        for verb in ACTION_VERBS
    )

    has_numbers = bool(re.search(
        r"\b\d+%|\b\d+\+|\b\d+\s*(years|months|users|projects)\b",
        lower_text
    ))

    word_count = len(text.split())
    score = 0

    score += 15 if word_count >= 150 else (
        10 if word_count >= 70 else 5
    )
    score += 10 if has_email else 0
    score += 5 if has_phone else 0
    score += (
        20 if len(detected_skills) >= 6
        else 12 if len(detected_skills) >= 3
        else 5 if detected_skills else 0
    )
    score += 10 if "Education" in found_sections else 0
    score += 15 if "Experience" in found_sections else 0
    score += 10 if "Projects" in found_sections else 0
    score += 5 if "Certifications" in found_sections else 0
    score += 5 if action_count >= 3 else (
        2 if action_count else 0
    )
    score += 5 if has_numbers else 0
    score = min(score, 100)

    strengths = []

    if has_email:
        strengths.append("Contact email is included.")
    if has_phone:
        strengths.append("Phone number is included.")
    if len(detected_skills) >= 5:
        strengths.append("Good variety of skills is mentioned.")
    elif detected_skills:
        strengths.append("Relevant skills are mentioned.")
    if "Projects" in found_sections:
        strengths.append("Project details are included.")
    if "Experience" in found_sections:
        strengths.append("Work experience section is present.")
    if action_count >= 3:
        strengths.append("Resume uses strong action words.")
    if has_numbers:
        strengths.append("Resume includes measurable achievements.")
    if not strengths:
        strengths.append(
            "Resume content has been extracted successfully."
        )

    weaknesses = []

    if not has_email:
        weaknesses.append("Add a professional email address.")
    if not has_phone:
        weaknesses.append("Add your contact phone number.")
    if len(detected_skills) < 5:
        weaknesses.append("Include more relevant professional skills.")
    if "Projects" not in found_sections:
        weaknesses.append(
            "Add a projects section with project details."
        )
    if "Experience" not in found_sections:
        weaknesses.append(
            "Add relevant work or internship experience, if applicable."
        )
    if not has_numbers:
        weaknesses.append(
            "Include measurable results and achievements."
        )

    suggestions = [
        "Use clear headings and consistent formatting.",
        "Customize your resume according to the job description.",
        "Use action verbs to describe your achievements.",
        "Keep your resume concise and relevant."
    ]

    if not has_email or not has_phone:
        suggestions.append("Complete your contact information.")
    if "Projects" not in found_sections:
        suggestions.append("Add academic or personal projects.")
    if "Certifications" not in found_sections:
        suggestions.append(
            "Include relevant certifications if available."
        )

    if score >= 80:
        rating = "Excellent"
    elif score >= 60:
        rating = "Good"
    elif score >= 40:
        rating = "Average"
    else:
        rating = "Needs Improvement"

    return {
        "score": score,
        "rating": rating,
        "skills": detected_skills,
        "sections": found_sections,
        "missing_sections": missing_sections,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "suggestions": suggestions,
        "word_count": word_count
    }


# --------------------------------------------------
# ROUTES
# --------------------------------------------------
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyze", methods=["GET", "POST"])
def analyze():
    if request.method == "GET":
        return render_template("analyze.html")

    uploaded_file = request.files.get("resume")

    if not uploaded_file or not uploaded_file.filename:
        return "Please select a resume first.", 400

    filename = secure_filename(uploaded_file.filename)

    if not allowed_file(filename):
        return "Only PDF and DOCX files are supported.", 400

    try:
        file_data = io.BytesIO(uploaded_file.read())

        if filename.lower().endswith(".pdf"):
            extracted_text = extract_pdf_text(file_data)
        else:
            extracted_text = extract_docx_text(file_data)

        if not extracted_text.strip():
            return (
                "No readable text found. Please upload a text-based PDF or DOCX.",
                400
            )

        result = analyze_resume(extracted_text)
        result["ai_feedback"] = get_gemini_feedback(extracted_text)

        session["resume_skills"] = result["skills"]
        session["resume_filename"] = filename
        session["resume_uploaded"] = True

        return render_template(
            "results.html",
            filename=filename,
            extracted_text=extracted_text,
            result=result
        )

    except Exception as error:
        app.logger.exception("Resume analysis failed")
        return (
            f"Unable to process this resume: "
            f"{type(error).__name__}: {error}",
            400
        )


@app.route("/upload")
def upload():
    return render_template("analyze.html")


@app.route("/job_match", methods=["GET", "POST"])
def job_match():
    match_result = None
    error = None

    resume_skills = session.get("resume_skills", [])
    resume_filename = session.get("resume_filename", "")
    resume_uploaded = session.get("resume_uploaded", False)

    job_recommendations = get_job_recommendations(resume_skills)

    if request.method == "POST":
        if not resume_uploaded:
            error = "Please analyze your resume first."

        else:
            job_description = request.form.get(
                "job_description", ""
            ).strip()

            if not job_description:
                error = "Please enter a Job Description."

            else:
                job_skills = detect_skills(job_description)

                if not job_skills:
                    error = (
                        "No recognized skills found in this Job Description. "
                        "Please add technical or professional skills."
                    )

                else:
                    matched_skills = [
                        skill for skill in job_skills
                        if skill in resume_skills
                    ]

                    missing_skills = [
                        skill for skill in job_skills
                        if skill not in resume_skills
                    ]

                    additional_skills = [
                        skill for skill in resume_skills
                        if skill not in job_skills
                    ]

                    total_job_skills = len(job_skills)
                    total_matched = len(matched_skills)

                    percentage = round(
                        total_matched / total_job_skills * 100
                    )

                    if percentage >= 80:
                        rating = "Excellent Match"
                    elif percentage >= 60:
                        rating = "Good Match"
                    elif percentage >= 40:
                        rating = "Moderate Match"
                    else:
                        rating = "Low Match"

                    learning_suggestions = [
                        {
                            "skill": skill,
                            "suggestion": SKILL_LEARNING.get(
                                skill,
                                f"Study {skill} and practise it through a small project."
                            )
                        }
                        for skill in missing_skills
                    ]

                    improvement_suggestions = [
                        "Focus on missing skills and learn them through practical exercises.",
                        "Build projects related to the target job role.",
                        "Add measurable achievements to your resume.",
                        "Use relevant job keywords naturally in your resume.",
                        "Keep your resume clear, professional and ATS-friendly."
                    ]

                    action_plan = [
                        {
                            "title": "Learn Missing Skills",
                            "description": (
                                "Choose the important missing skills "
                                "and learn their fundamentals."
                            )
                        },
                        {
                            "title": "Build Practical Projects",
                            "description": (
                                "Create small projects using the skills "
                                "required for this job."
                            )
                        },
                        {
                            "title": "Improve Your Resume",
                            "description": (
                                "Add relevant projects, skills and "
                                "measurable achievements to your resume."
                            )
                        },
                        {
                            "title": "Prepare for Interviews",
                            "description": (
                                "Revise technical concepts and practise "
                                "common interview questions."
                            )
                        }
                    ]

                    ai_feedback = get_gemini_job_feedback(
                        resume_skills,
                        job_description,
                        matched_skills,
                        missing_skills
                    )

                    match_result = {
                        "percentage": percentage,
                        "rating": rating,
                        "total_matched": total_matched,
                        "total_job_skills": total_job_skills,
                        "matched_skills": matched_skills,
                        "missing_skills": missing_skills,
                        "additional_skills": additional_skills,
                        "learning_suggestions": learning_suggestions,
                        "improvement_suggestions": improvement_suggestions,
                        "action_plan": action_plan,
                        "ai_feedback": ai_feedback
                    }

    return render_template(
        "job_match.html",
        match_result=match_result,
        error=error,
        resume_skills=resume_skills,
        resume_filename=resume_filename,
        resume_uploaded=resume_uploaded,
        job_recommendations=job_recommendations
    )


@app.route("/about")
def about():
    return render_template("about.html")


@app.errorhandler(413)
def file_too_large(error):
    return "File is too large. Maximum upload size is 10 MB.", 413


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
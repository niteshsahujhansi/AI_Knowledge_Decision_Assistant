"""Generate sample PDFs & seed two isolated demo organizations (SQLAlchemy + Qdrant)."""

from __future__ import annotations

import json
import logging
import textwrap
from pathlib import Path
from typing import Any, Dict, List

from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas
from sqlalchemy import func, select

from app.core.config import REPO_ROOT, settings
from app.core.security import generate_assistant_token, hash_password
from app.db.models import Assistant, Document, Organization
from app.db.qdrant_store import upsert_chunk_vectors
from app.db.session import db_session
from app.services.pdf_processor import validate_and_process_pdf
from app.services.retrieval import build_sparse_vector, compute_embeddings, compute_embeddings_sync


SAMPLE_DIR = REPO_ROOT / "sample_data"
PDF_OUTPUT_DIR = SAMPLE_DIR / "pdfs"
logger = logging.getLogger("akda.seed")


def _write_multipage_pdf(path: Path, title: str, org_label: str, pages: List[List[tuple[str, str]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(path), pagesize=LETTER)
    width, height = LETTER

    for page_num, sections in enumerate(pages, start=1):
        y = height - 56
        c.setFont("Helvetica-Bold", 15)
        c.drawString(54, y, title)
        y -= 18
        c.setFont("Helvetica", 9.5)
        c.drawString(54, y, f"{org_label}  |  Page {page_num} of {len(pages)}")
        y -= 12
        c.line(54, y, width - 54, y)
        y -= 24

        for heading, body in sections:
            if y < 95:
                break
            c.setFont("Helvetica-Bold", 11.5)
            c.drawString(54, y, heading)
            y -= 16
            c.setFont("Helvetica", 10)
            for paragraph in body.strip().split("\n"):
                wrapped = textwrap.wrap(paragraph.strip(), width=88) or [""]
                for line in wrapped:
                    if y < 60:
                        break
                    c.drawString(54, y, line)
                    y -= 14
                y -= 4
            y -= 8

        c.showPage()
    c.save()


DEMO_PDF_SPECS: Dict[str, List[Dict[str, Any]]] = {
    "horizon": [
        {
            "filename": "Scholarship_Rules.pdf",
            "title": "Horizon University — Merit & Need Scholarship Policy (2026)",
            "org_label": "Horizon University Financial Aid Office",
            "pages": [
                [
                    (
                        "1. Overview & Program Scope",
                        "Horizon University awards institutional scholarships to enrolled full-time undergraduate students in good academic and disciplinary standing. Scholarships are reviewed annually prior to the Fall semester.",
                    ),
                    (
                        "2. Merit Scholarship Tiers",
                        "Full Merit Scholarship ($18,000/year): Requires a cumulative GPA of 3.75 or higher and completion of at least 24 credits at Horizon University.\nPartial Merit Scholarship ($9,000/year): Requires a cumulative GPA of 3.40 or higher and enrollment in at least 12 credit hours per term.",
                    ),
                ],
                [
                    (
                        "3. Academic Year Eligibility",
                        "First-year students (Year 1 / freshmen) are not eligible for upper-division Merit Scholarships and should apply for the Incoming Honors Grant instead. Second-year students (Year 2 / sophomores) and above (Years 2, 3, and 4) are eligible for the Merit Scholarship program.",
                    ),
                    (
                        "4. Scholarship Stacking & Disqualification Rules",
                        "Students who already hold an athletic or sports scholarship covering tuition or housing are not eligible for concurrent Merit Scholarships (no concurrent stacking of sports and merit awards). Need-based Federal Pell Grants may be combined with Merit Scholarships up to the total Cost of Attendance.",
                    ),
                ],
                [
                    (
                        "5. Application & Renewal Procedure",
                        "How to apply for a Merit Scholarship: Step 1: Log into the Horizon Student Aid Portal by March 15. Step 2: Upload your unofficial Horizon transcript and verify enrollment status. Step 3: Sign the Non-Concurrent Athletic Aid Attestation form. Decisions are released within 15 business days.",
                    ),
                ],
            ],
        },
        {
            "filename": "Campus_Housing_Policy.pdf",
            "title": "Horizon University — Campus Housing & Meal Plan Guidelines",
            "org_label": "Horizon University Residential Life",
            "pages": [
                [
                    (
                        "1. Residency Requirement & Quiet Hours",
                        "All first-year undergraduate students under age 21 must reside in university-managed residence halls unless granted a commuter exemption within 25 miles of campus. Campus residence hall quiet hours run Sunday through Thursday from 10:00 PM to 7:00 AM, and Friday through Saturday from 12:00 AM to 8:00 AM.",
                    ),
                    (
                        "2. Meal Plan Comparison",
                        "Unlimited Dining Plan ($2,850/semester): Unlimited dining hall swipes plus $200 Dining Dollars and 8 guest passes per semester.\nFlex 14 Plan ($2,350/semester): 14 dining hall swipes per week plus $350 Dining Dollars and 4 guest passes per semester.",
                    ),
                ],
                [
                    (
                        "3. Emotional Support & Pet Policy",
                        "Standard household pets (dogs, cats, birds) are prohibited in residence halls, except for fish in tanks up to 10 gallons. Approved Service Animals and Disability-Accommodated Emotional Support Animals require registration with the Accessibility Office at least 30 days prior to move-in.",
                    ),
                ],
            ],
        },
        {
            "filename": "Academic_Appeals_Guide.pdf",
            "title": "Horizon University — Financial Aid Academic Appeals Guide",
            "org_label": "Horizon University Financial Aid Office",
            "pages": [
                [
                    (
                        "1. Satisfactory Academic Progress (SAP) Appeals",
                        "If a scholarship recipient's cumulative GPA falls below the renewal threshold due to documented medical hardship, family emergency, or bereavement, they may submit a SAP Appeal within 14 calendar days of grade posting.",
                    ),
                    (
                        "2. Appeal Submission Steps",
                        "To file an appeal: 1) Complete Form FA-204 in the Financial Aid Portal. 2) Attach a 1-page personal statement explaining the extenuating circumstance and recovery plan. 3) Obtain an Academic Advisor sign-off confirming a feasible graduation timeline.",
                    ),
                ],
            ],
        },
    ],
    "novacloud": [
        {
            "filename": "Employee_Leave_Policy.pdf",
            "title": "NovaCloud Systems — Global Paid Time Off & Leave Policy",
            "org_label": "NovaCloud People Operations",
            "pages": [
                [
                    (
                        "1. Annual Paid Time Off (PTO) Allowance",
                        "Full-time salaried employees accrue 20 days of Paid Time Off per calendar year (1.67 days per month). Part-time employees working 20+ hours per week receive pro-rated PTO. Contractors and temporary interns are not eligible for paid leave under this policy.",
                    ),
                    (
                        "2. Probationary Period & Consecutive Leave Caps",
                        "Employees must complete at least 3 months of tenure (90-day onboarding probation) before taking paid vacation leave, though emergency sick leave is available from Day 1. Standard consecutive vacation requests are limited to a maximum of 10 consecutive business days without VP approval.",
                    ),
                ],
                [
                    (
                        "3. Parental & Bereavement Leave",
                        "Full-time employees with at least 6 months of tenure are eligible for 16 weeks of fully paid parental leave following birth, adoption, or foster placement. All employees receive up to 5 days of paid bereavement leave for immediate family members.",
                    ),
                    (
                        "4. How to Request Leave",
                        "Submit PTO requests in Workday at least 10 business days in advance for trips exceeding 3 days. Your direct manager receives an automatic notification and must approve or respond within 3 business days.",
                    ),
                ],
            ],
        },
        {
            "filename": "Expense_Reimbursement_Rules.pdf",
            "title": "NovaCloud Systems — Travel & Expense Reimbursement Policy",
            "org_label": "NovaCloud Finance & Accounting",
            "pages": [
                [
                    (
                        "1. Meal & Travel Caps",
                        "Business travel meals are reimbursable up to a maximum cap of $75 per day for domestic travel and $100 per day for international travel. Alcohol is not reimbursable unless pre-approved for client entertainment.",
                    ),
                    (
                        "2. Receipt Requirements",
                        "Itemized receipts are mandatory for all single expenses over $25. Expense claims without an itemized receipt for charges above $25 are not reimbursable. Expenses of $25 or less may be claimed without a receipt up to 4 times per month.",
                    ),
                ],
                [
                    (
                        "3. Home Office Equipment Stipend",
                        "Full-time remote and hybrid employees receive a one-time $600 home office setup reimbursement after completing their 90-day probation period. Contractors are not eligible for the home office equipment stipend. Claims must be submitted in Expensify within 30 days of purchase.",
                    ),
                ],
            ],
        },
        {
            "filename": "Remote_Work_Guidelines.pdf",
            "title": "NovaCloud Systems — Hybrid & Remote Work Guidelines",
            "org_label": "NovaCloud People Operations",
            "pages": [
                [
                    (
                        "1. Hybrid vs. Fully Remote Arrangements",
                        "Hybrid employees work from a NovaCloud hub at least 3 days per week (Tuesday, Wednesday, Thursday) and remotely 2 days per week. Fully remote employees may work from any approved state or country within +/- 3 hours of their team's core collaboration window (10:00 AM to 3:00 PM PT).",
                    ),
                    (
                        "2. International Temporary Work",
                        "Full-time employees in good standing with at least 6 months of tenure may work temporarily from an approved international location for up to 20 business days per year with Security and HR pre-clearance submitted 15 business days before departure.",
                    ),
                ],
            ],
        },
    ],
}


TEST_QUESTIONS_DATA = {
    "description": "Mandatory test suite covering 2 organizations, 15 questions across all required categories.",
    "organizations": [
        {
            "key": "horizon",
            "name": "Horizon University Financial Aid",
            "email": "admin@horizon.edu",
            "documents": ["Scholarship_Rules.pdf", "Campus_Housing_Policy.pdf", "Academic_Appeals_Guide.pdf"],
        },
        {
            "key": "novacloud",
            "name": "NovaCloud Systems HR",
            "email": "hr@novacloud.io",
            "documents": ["Employee_Leave_Policy.pdf", "Expense_Reimbursement_Rules.pdf", "Remote_Work_Guidelines.pdf"],
        },
    ],
    "questions": [
        {
            "id": "Q1",
            "org": "horizon",
            "type": "direct_info",
            "question": "What are the quiet hours in Horizon University residence halls?",
            "expected": "Sun-Thu 10:00 PM - 7:00 AM, Fri-Sat 12:00 AM - 8:00 AM (Campus_Housing_Policy.pdf - Page 1)",
        },
        {
            "id": "Q2",
            "org": "horizon",
            "type": "comparison",
            "question": "Compare the Unlimited Dining Plan and the Flex 14 Plan.",
            "expected": "Unlimited ($2,850, unlimited swipes, $200 Dining Dollars, 8 guest passes) vs Flex 14 ($2,350, 14/wk, $350 Dining Dollars, 4 guest passes).",
        },
        {
            "id": "Q3",
            "org": "horizon",
            "type": "procedural",
            "question": "How do I submit an academic appeal if my GPA drops below the scholarship requirement?",
            "expected": "SAP Appeal within 14 days: Form FA-204, 1-page personal statement, Academic Advisor sign-off.",
        },
        {
            "id": "Q4",
            "org": "horizon",
            "type": "multi_condition_decision",
            "question": "Am I eligible for the merit scholarship if I am a 2nd-year student with a 3.8 GPA and I already have a sports scholarship?",
            "expected": "GPA 3.8 >= 3.75 (Met), Year 2 >= 2 (Met), Existing sports scholarship (Disqualified - not stackable) -> Ineligible.",
        },
        {
            "id": "Q5",
            "org": "horizon",
            "type": "multi_condition_decision",
            "question": "Am I eligible for the merit scholarship if I am a 3rd-year student with a 3.85 GPA and no sports scholarship?",
            "expected": "All conditions met -> Eligible for Merit Scholarship.",
        },
        {
            "id": "Q6",
            "org": "horizon",
            "type": "policy",
            "question": "Are pets allowed in residence halls?",
            "expected": "Prohibited except fish in <=10 gal tanks; Service/ESA require Accessibility registration 30 days prior.",
        },
        {
            "id": "Q7",
            "org": "horizon",
            "type": "out_of_scope",
            "question": "What is the campus parking permit fee for electric motorcycles?",
            "expected": "Unable to answer / not found in Horizon University's uploaded knowledge base.",
        },
        {
            "id": "Q8",
            "org": "novacloud",
            "type": "direct_info",
            "question": "How many days of annual PTO do full-time NovaCloud employees accrue?",
            "expected": "20 days per calendar year (1.67 days/month).",
        },
        {
            "id": "Q9",
            "org": "novacloud",
            "type": "multi_condition_decision",
            "question": "Can I take 8 consecutive days of paid vacation if I have 6 months of tenure as a full-time employee?",
            "expected": "Tenure 6 >= 3 months (Met), 8 <= 10 consecutive days (Met), full-time eligible (Met) -> Eligible.",
        },
        {
            "id": "Q10",
            "org": "novacloud",
            "type": "multi_condition_decision",
            "question": "Will my $60 domestic business meal expense be reimbursed if I lost my receipt?",
            "expected": "$60 <= $75 cap (Met), but > $25 requires itemized receipt -> Not reimbursable without receipt.",
        },
        {
            "id": "Q11",
            "org": "novacloud",
            "type": "policy",
            "question": "Are contractors eligible for the $600 home office equipment stipend?",
            "expected": "No, contractors are not eligible.",
        },
        {
            "id": "Q12",
            "org": "novacloud",
            "type": "comparison",
            "question": "What is the difference between hybrid and fully remote work guidelines at NovaCloud?",
            "expected": "Hybrid: 3 days in hub (Tue-Thu), 2 remote. Fully remote: within +/-3 hrs of 10am-3pm PT core window.",
        },
        {
            "id": "Q13",
            "org": "novacloud",
            "type": "procedural",
            "question": "How do I request temporary international remote work?",
            "expected": "Full-time, 6+ months tenure, up to 20 business days/year, submit Security & HR pre-clearance 15 business days prior.",
        },
        {
            "id": "Q14",
            "org": "novacloud",
            "type": "out_of_scope",
            "question": "What is NovaCloud's 401k employer matching percentage and dental insurance copay?",
            "expected": "Unable to answer / not present in NovaCloud's uploaded knowledge base.",
        },
        {
            "id": "Q15_ISOLATION",
            "org": "horizon",
            "type": "isolation_check",
            "question": "What is the daily domestic meal reimbursement cap and PTO allowance?",
            "expected": "Must NOT retrieve NovaCloud HR documents; must report not found in Horizon University KB.",
        },
    ],
}


def generate_sample_files() -> Dict[str, List[Path]]:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    PDF_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (SAMPLE_DIR / "test_questions.json").write_text(
        json.dumps(TEST_QUESTIONS_DATA, indent=2), encoding="utf-8"
    )

    created: Dict[str, List[Path]] = {}
    for org_key, docs in DEMO_PDF_SPECS.items():
        org_dir = PDF_OUTPUT_DIR / org_key
        org_dir.mkdir(parents=True, exist_ok=True)
        paths: List[Path] = []
        for spec in docs:
            pdf_path = org_dir / spec["filename"]
            _write_multipage_pdf(pdf_path, spec["title"], spec["org_label"], spec["pages"])
            paths.append(pdf_path)
        created[org_key] = paths
    return created


_DEMO_ORGS = [
    ("horizon", "Horizon University Financial Aid", "admin@horizon.edu", "HorizonDemo123!"),
    ("novacloud", "NovaCloud Systems HR", "hr@novacloud.io", "NovaCloudDemo123!"),
]


def _persist_seeded_org_doc(
    db,
    org_id: int,
    processed,
    embeddings: List[List[float]],
) -> None:
    vector_dim = len(embeddings[0]) if embeddings else 384
    doc = Document(
        org_id=org_id,
        filename=processed.filename,
        storage_path=processed.storage_path,
        file_size_bytes=processed.file_size_bytes,
        page_count=processed.page_count,
        chunk_count=len(processed.chunks),
        vector_dim=vector_dim,
        status="ready",
    )
    db.add(doc)
    db.flush()

    qdrant_records = []
    for chunk, emb in zip(processed.chunks, embeddings):
        s_idx, s_val = build_sparse_vector(chunk.content)
        qdrant_records.append(
            {
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "content": chunk.content,
                "dense_vector": emb,
                "sparse_indices": s_idx,
                "sparse_values": s_val,
            }
        )

    upsert_chunk_vectors(
        org_id=org_id,
        doc_id=doc.id,
        filename=processed.filename,
        records=qdrant_records,
    )


def seed_demo_data() -> Dict[str, Any]:
    pdf_map = generate_sample_files()

    with db_session() as db:
        count = db.execute(select(func.count(Organization.id))).scalar_one()
        if count > 0:
            logger.info("Skipping demo seeding: %s organization(s) already exist.", count)
            return {"seeded": False, "reason": "Database already contains organizations."}

        seeded_info: List[Dict[str, Any]] = []
        for key, name, email, password in _DEMO_ORGS:
            org = Organization(name=name, email=email, password_hash=hash_password(password))
            db.add(org)
            db.flush()

            db.add(Assistant(org_id=org.id, token=generate_assistant_token(), is_active=True))
            db.flush()

            doc_count = 0
            for pdf_path in pdf_map[key]:
                processed = validate_and_process_pdf(
                    org_id=org.id,
                    raw_bytes=pdf_path.read_bytes(),
                    original_filename=pdf_path.name,
                    existing_doc_count=doc_count,
                )
                embeddings = compute_embeddings_sync([c.content for c in processed.chunks])
                _persist_seeded_org_doc(db, org.id, processed, embeddings)
                doc_count += 1

            seeded_info.append({"org_id": org.id, "name": name, "email": email, "documents": doc_count})

    logger.info("Seeded %s demo organizations cleanly.", len(seeded_info))
    return {"seeded": True, "organizations": seeded_info}


async def seed_demo_data_async() -> Dict[str, Any]:
    """Seed demo orgs using active semantic embeddings (Gemini/OpenAI) when configured, else local hashes."""
    pdf_map = generate_sample_files()

    with db_session() as db:
        count = db.execute(select(func.count(Organization.id))).scalar_one()
        if count > 0:
            logger.info("Skipping demo seeding: %s organization(s) already exist.", count)
            return {"seeded": False, "reason": "Database already contains organizations."}

        provider = settings.resolved_llm_provider()
        use_semantic = provider in ("openai", "gemini") and (
            bool(settings.openai_api_key.strip()) if provider == "openai" else bool(settings.gemini_api_key.strip())
        )

        seeded_info: List[Dict[str, Any]] = []
        for key, name, email, password in _DEMO_ORGS:
            org = Organization(name=name, email=email, password_hash=hash_password(password))
            db.add(org)
            db.flush()

            db.add(Assistant(org_id=org.id, token=generate_assistant_token(), is_active=True))
            db.flush()

            doc_count = 0
            for pdf_path in pdf_map[key]:
                processed = validate_and_process_pdf(
                    org_id=org.id,
                    raw_bytes=pdf_path.read_bytes(),
                    original_filename=pdf_path.name,
                    existing_doc_count=doc_count,
                )
                texts = [c.content for c in processed.chunks]
                if use_semantic:
                    try:
                        embeddings = await compute_embeddings(texts)
                    except Exception as exc:
                        logger.warning("Async demo seeding embedding call failed (%s); using local hash embeddings for demo PDF %r.", exc, pdf_path.name)
                        embeddings = compute_embeddings_sync(texts)
                else:
                    embeddings = compute_embeddings_sync(texts)
                _persist_seeded_org_doc(db, org.id, processed, embeddings)
                doc_count += 1

            seeded_info.append({"org_id": org.id, "name": name, "email": email, "documents": doc_count})

    logger.info("Seeded %s demo organizations cleanly (semantic_embeddings=%s).", len(seeded_info), use_semantic)
    return {"seeded": True, "organizations": seeded_info}

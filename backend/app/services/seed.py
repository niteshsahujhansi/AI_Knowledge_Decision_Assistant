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
    "nalanda": [
        {
            "filename": "Admission_and_Scholarship_Rules.pdf",
            "title": "Nalanda Public School (CBSE) — Admission & Merit Fee Waiver Policy (2026-27)",
            "org_label": "Nalanda Public School Admissions & Accounts Office, New Delhi",
            "pages": [
                [
                    (
                        "1. Class XI Stream Eligibility & Overview",
                        "Nalanda Public School admits students to Class XI across Science, Commerce, and Humanities streams based on Class X CBSE Board examination results. Science stream requires at least 85% aggregate marks, while Commerce requires at least 75% aggregate marks.",
                    ),
                    (
                        "2. Swami Vivekananda Merit Fee Waiver Tiers",
                        "Full Merit Fee Waiver (INR 45,000/year — 50% tuition waiver): Requires at least 90% aggregate marks in Class X Board exams and a minimum of 85% attendance in the previous academic year.\nPartial Merit Fee Waiver (INR 22,500/year — 25% tuition waiver): Requires at least 82% aggregate marks in Class X Board exams and at least 80% attendance.",
                    ),
                ],
                [
                    (
                        "3. Attendance & Concession Stacking Rules",
                        "Students with less than 75% attendance in the previous academic year or pending library/laboratory dues are not eligible for any institutional Merit Fee Waiver. Students who already hold a Sports Quota Concession or Government Scholarship are not eligible for concurrent Merit Fee Waivers (no double fee concession stacking).",
                    ),
                    (
                        "4. Sibling Concession Rule",
                        "A 15% Sibling Tuition Concession is available on quarterly tuition fees when two or more real siblings are concurrently enrolled in Classes I to XII at Nalanda Public School.",
                    ),
                ],
                [
                    (
                        "5. Application & Verification Procedure",
                        "How to apply for a Merit Fee Waiver: Step 1: Submit Form NPS-ADM-101 on the Nalanda Parent Portal by April 10. Step 2: Upload self-attested Class X CBSE marksheet, Transfer Certificate (TC), and Aadhaar card copy. Step 3: Sign the Non-Concurrent Concession Declaration form. Decisions are released within 10 working days.",
                    ),
                ],
            ],
        },
        {
            "filename": "School_Timings_and_Transport_Rules.pdf",
            "title": "Nalanda Public School (CBSE) — Timings, Transport & Discipline Guidelines",
            "org_label": "Nalanda Public School Administration",
            "pages": [
                [
                    (
                        "1. School Timings & Assembly Schedule",
                        "Summer school timings (April to October) run Monday through Friday from 7:45 AM to 1:45 PM, with 1st and 3rd Saturday activity clubs from 8:00 AM to 11:30 AM. Winter school timings (November to March) run from 8:15 AM to 2:15 PM.",
                    ),
                    (
                        "2. School Bus Transport Plan Comparison",
                        "Zone A Short Route (INR 3,200/month, up to 6 km radius): AC GPS-tracked bus with RFID boarding SMS alerts to parents.\nZone B Extended Route (INR 4,600/month, 6 to 15 km radius): AC GPS-tracked bus, RFID parent SMS alerts, dedicated lady bus attendant, and afternoon activity drop.",
                    ),
                ],
                [
                    (
                        "3. Mobile Phone & Medical Leave Policy",
                        "Mobile phones, smartwatches, and personal electronic gadgets are strictly prohibited inside school classrooms; confiscated devices are held by the Principal's office for 7 working days. Medical leave exceeding 3 consecutive school days requires a registered doctor's fitness certificate submitted within 2 days of rejoining.",
                    ),
                ],
            ],
        },
        {
            "filename": "CBSE_Exam_and_Reevaluation_Guide.pdf",
            "title": "Nalanda Public School (CBSE) — Promotion & Answer-Sheet Re-evaluation Guide",
            "org_label": "Nalanda Public School Examination Cell",
            "pages": [
                [
                    (
                        "1. CBSE Promotion & Attendance Norms",
                        "To pass Classes IX to XII, students must secure at least 33% marks separately in theory and internal/practical assessment per subject and maintain at least 75% attendance as mandated by CBSE norms.",
                    ),
                    (
                        "2. Marks Verification & Re-evaluation Steps",
                        "To request answer-sheet verification or re-evaluation: 1) Submit Form NPS-EXAM-12 within 7 working days of result declaration. 2) Pay a verification fee of INR 500 per subject through the School ERP UPI gateway. 3) The Examination Coordinator releases updated marks within 12 working days.",
                    ),
                ],
            ],
        },
    ],
    "vidyamandir": [
        {
            "filename": "Staff_and_Student_Leave_Policy.pdf",
            "title": "Vidya Mandir International School (ICSE) — Staff & Student Leave Policy",
            "org_label": "Vidya Mandir Administration, Bengaluru",
            "pages": [
                [
                    (
                        "1. Annual Paid Leave Allowance (Faculty & Staff)",
                        "Full-time teachers and permanent administrative staff accrue 18 days of Paid Leave per academic year (1.5 days per month). Part-time visiting coaches working 20+ hours per week receive pro-rated leave. Temporary contractors and guest faculty are not eligible for paid leave under this policy.",
                    ),
                    (
                        "2. Probation Period & Consecutive Leave Caps",
                        "Staff must complete at least 3 months of tenure (90-day onboarding probation) before taking planned casual paid leave, though emergency medical leave is available from Day 1. Standard consecutive casual leave requests are limited to a maximum of 10 consecutive working days without Principal approval.",
                    ),
                ],
                [
                    (
                        "3. Parental Leave, TC Notice & ERP Submission",
                        "Confirmed full-time staff with at least 6 months of tenure are eligible for 26 weeks of paid maternity leave (or 15 days paid paternity leave). Parents seeking a student Transfer Certificate (TC) must submit Form VM-TC-04 at least 30 days in advance. Submit staff leave requests in the Vidya Mandir ERP at least 7 working days ahead for leave exceeding 2 days.",
                    ),
                ],
            ],
        },
        {
            "filename": "Excursion_and_Expense_Rules.pdf",
            "title": "Vidya Mandir International School (ICSE) — Excursion & Expense Reimbursement Rules",
            "org_label": "Vidya Mandir Finance & Accounts",
            "pages": [
                [
                    (
                        "1. Outstation Trip & Meal Reimbursement Caps",
                        "Escorting teachers on approved outstation educational trips are reimbursed meals up to a maximum cap of INR 1,200 per day for domestic school trips and INR 2,500 per day for international exchange trips.",
                    ),
                    (
                        "2. GST Receipt Requirements",
                        "Itemized GST receipts are mandatory for all single expenses over INR 500. Expense claims without an itemized GST receipt for charges above INR 500 are not reimbursable. Minor expenses of INR 500 or less may be claimed on self-declaration up to 4 times per month.",
                    ),
                ],
                [
                    (
                        "3. Teacher Laptop Grant & Caution Deposit",
                        "Confirmed full-time teachers receive a one-time INR 12,000 Teacher Laptop Grant after completing their 90-day probation period. Visiting contractors are not eligible for the Teacher Laptop Grant. Student caution deposit (INR 15,000) is refunded within 21 working days after TC and library clearance.",
                    ),
                ],
            ],
        },
        {
            "filename": "Olympiad_and_Club_Guidelines.pdf",
            "title": "Vidya Mandir International School (ICSE) — Co-Curricular Clubs & Olympiad Policy",
            "org_label": "Vidya Mandir Student Enrichment Cell",
            "pages": [
                [
                    (
                        "1. Day Scholar Clubs vs. Weekend Olympiad Camp",
                        "Day Scholar Hobby Clubs run Wednesday and Friday from 2:30 PM to 4:00 PM (included in regular school fees). Weekend STEM & Olympiad Camp runs Saturdays from 9:00 AM to 12:30 PM (INR 4,500 per term, including printed mock test booklets).",
                    ),
                    (
                        "2. National Olympiad Travel Sponsorship",
                        "Students in Classes VIII to XII in good disciplinary standing with at least 85% attendance may apply for 100% travel sponsorship for National/International Olympiads by submitting Form VM-OLY-09 with parent consent 15 working days before the competition.",
                    ),
                ],
            ],
        },
    ],
}


TEST_QUESTIONS_DATA = {
    "description": "Mandatory test suite covering 2 Indian school organizations, 15 questions across all required categories.",
    "organizations": [
        {
            "key": "nalanda",
            "name": "Nalanda Public School (CBSE)",
            "email": "admin@nalandapublic.edu.in",
            "documents": [
                "Admission_and_Scholarship_Rules.pdf",
                "School_Timings_and_Transport_Rules.pdf",
                "CBSE_Exam_and_Reevaluation_Guide.pdf",
            ],
        },
        {
            "key": "vidyamandir",
            "name": "Vidya Mandir International School (ICSE)",
            "email": "office@vidyamandir.edu.in",
            "documents": [
                "Staff_and_Student_Leave_Policy.pdf",
                "Excursion_and_Expense_Rules.pdf",
                "Olympiad_and_Club_Guidelines.pdf",
            ],
        },
    ],
    "questions": [
        {
            "id": "Q1",
            "org": "nalanda",
            "type": "direct_info",
            "question": "What are the summer and winter school timings at Nalanda Public School?",
            "expected": "Summer (Apr-Oct): 7:45 AM - 1:45 PM; Winter (Nov-Mar): 8:15 AM - 2:15 PM (School_Timings_and_Transport_Rules.pdf - Page 1)",
        },
        {
            "id": "Q2",
            "org": "nalanda",
            "type": "comparison",
            "question": "Compare the Zone A Short Route and Zone B Extended Route school bus plans.",
            "expected": "Zone A (INR 3,200/mo, <=6 km, AC GPS + RFID SMS) vs Zone B (INR 4,600/mo, 6-15 km, AC GPS + RFID + lady attendant + afternoon drop).",
        },
        {
            "id": "Q3",
            "org": "nalanda",
            "type": "procedural",
            "question": "How do I apply for CBSE answer-sheet verification or marks re-evaluation?",
            "expected": "Submit Form NPS-EXAM-12 within 7 working days, pay INR 500 per subject via School ERP UPI, updated marks in 12 working days.",
        },
        {
            "id": "Q4",
            "org": "nalanda",
            "type": "multi_condition_decision",
            "question": "Am I eligible for the Merit Fee Waiver if I scored 92% in Class X boards with 88% attendance and already hold a Sports Quota Concession?",
            "expected": "92% >= 90% (Met), 88% >= 85% attendance (Met), Existing Sports Quota Concession (Disqualified - no double stacking) -> Ineligible.",
        },
        {
            "id": "Q5",
            "org": "nalanda",
            "type": "multi_condition_decision",
            "question": "Am I eligible for the Merit Fee Waiver if I scored 91% in Class X boards with 89% attendance and no sports quota concession?",
            "expected": "All conditions met -> Eligible for Merit Fee Waiver.",
        },
        {
            "id": "Q6",
            "org": "nalanda",
            "type": "policy",
            "question": "Are mobile phones or smartwatches allowed inside Nalanda Public School classrooms?",
            "expected": "Strictly prohibited inside classrooms; confiscated for 7 working days on first violation.",
        },
        {
            "id": "Q7",
            "org": "nalanda",
            "type": "out_of_scope",
            "question": "What is the hostel laundry fee and swimming pool membership fee for non-students?",
            "expected": "Unable to answer / not found in Nalanda Public School's uploaded knowledge base.",
        },
        {
            "id": "Q8",
            "org": "vidyamandir",
            "type": "direct_info",
            "question": "How many days of Paid Leave do full-time Vidya Mandir teachers accrue per academic year?",
            "expected": "18 days per academic year (1.5 days/month).",
        },
        {
            "id": "Q9",
            "org": "vidyamandir",
            "type": "multi_condition_decision",
            "question": "Can I take 8 consecutive days of paid casual leave if I have 6 months of tenure as a full-time teacher?",
            "expected": "Tenure 6 >= 3 months (Met), 8 <= 10 consecutive working days (Met), full-time eligible (Met) -> Eligible.",
        },
        {
            "id": "Q10",
            "org": "vidyamandir",
            "type": "multi_condition_decision",
            "question": "Will my INR 900 domestic educational trip meal expense be reimbursed if I lost my GST receipt?",
            "expected": "INR 900 <= INR 1,200 cap (Met), but > INR 500 requires itemized GST receipt -> Not reimbursable without receipt.",
        },
        {
            "id": "Q11",
            "org": "vidyamandir",
            "type": "policy",
            "question": "Are visiting contractors eligible for the INR 12,000 Teacher Laptop Grant?",
            "expected": "No, visiting contractors are not eligible.",
        },
        {
            "id": "Q12",
            "org": "vidyamandir",
            "type": "comparison",
            "question": "What is the difference between Day Scholar Hobby Clubs and Weekend STEM & Olympiad Camp?",
            "expected": "Day Scholar: Wed & Fri 2:30-4:00 PM (included in tuition). Weekend Olympiad Camp: Sat 9:00 AM-12:30 PM (INR 4,500/term + mock booklets).",
        },
        {
            "id": "Q13",
            "org": "vidyamandir",
            "type": "procedural",
            "question": "How do students apply for National Olympiad travel sponsorship?",
            "expected": "Classes VIII-XII with >=85% attendance, submit Form VM-OLY-09 with parent consent 15 working days before competition.",
        },
        {
            "id": "Q14",
            "org": "vidyamandir",
            "type": "out_of_scope",
            "question": "What is the canteen samosa price and NEET JEE coaching batch fee?",
            "expected": "Unable to answer / not present in Vidya Mandir's uploaded knowledge base.",
        },
        {
            "id": "Q15_ISOLATION",
            "org": "nalanda",
            "type": "isolation_check",
            "question": "What is Vidya Mandir's INR 12,000 Teacher Laptop Grant and domestic excursion meal cap?",
            "expected": "Must NOT retrieve Vidya Mandir documents; must report not found in Nalanda Public School KB.",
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
    ("nalanda", "Nalanda Public School (CBSE)", "admin@nalandapublic.edu.in", "NalandaDemo123!"),
    ("vidyamandir", "Vidya Mandir International School (ICSE)", "office@vidyamandir.edu.in", "VidyaDemo123!"),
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

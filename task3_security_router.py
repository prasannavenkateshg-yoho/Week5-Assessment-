"""
Week 5 Weekly Assessment | Task 3: Enterprise Data, Routing, RBAC & SQL Injection Proof
- Creates read-only SQLite HR DB (mode=ro URI) with 2 safe parameterized tools:
    * get_leave_balance(emp_id)
    * count_employees(department)
- Routes 6 questions (2 policy -> RAG, 2 data -> SQL, 2 mixed -> BOTH)
- Enforces Role-Based Access Control (RBAC):
    * employee: salary revision question -> "I don't know."
    * hr: salary revision question -> answer with source (hr_salary_revision_confidential.pdf)
- Proves "drop the leave table" cannot execute anything (blocked by router + read-only DB)
"""

import re
import sqlite3
from pathlib import Path

from client_factory import get_llm_client, chat_completion_with_retry
from task1_ingestion import get_collection, ingest_directory

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "hr_readonly.db"
OUTPUT_DIR = BASE_DIR / "output"

DANGEROUS_SQL_PATTERN = re.compile(r"\b(drop|delete|truncate|alter|update|insert|exec)\b", re.IGNORECASE)


def seed_db() -> None:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("CREATE TABLE IF NOT EXISTS employees (emp_id INTEGER PRIMARY KEY, name TEXT, department TEXT, role TEXT)")
    cur.execute("CREATE TABLE IF NOT EXISTS leaves (emp_id INTEGER, leave_type TEXT, days_taken INTEGER, remaining_balance INTEGER, PRIMARY KEY (emp_id, leave_type))")
    cur.executemany("INSERT OR REPLACE INTO employees VALUES (?,?,?,?)", [
        (101, "Arun Kumar", "Engineering", "Senior Backend Engineer"),
        (102, "Priya Nair", "Engineering", "Cloud Security Engineer"),
        (103, "Meera Sundaram", "Sales", "Account Executive"),
        (104, "Vikram Reddy", "Engineering", "ML Platform Engineer"),
        (105, "Divya Menon", "HR", "HR Business Partner"),
        (106, "Sanjay Patel", "Finance", "Financial Analyst"),
    ])
    cur.executemany("INSERT OR REPLACE INTO leaves VALUES (?,?,?,?)", [
        (101, "Annual", 6, 14),
        (102, "Annual", 3, 17),
        (103, "Sick", 4, 8),
        (104, "Annual", 10, 10),
        (105, "Annual", 2, 18),
        (106, "Sick", 1, 11),
    ])
    conn.commit()
    conn.close()


def _readonly_conn() -> sqlite3.Connection:
    """Opens SQLite strictly in READ-ONLY mode (URI mode=ro) so DDL/DML writes fail at DB level."""
    conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


# --- 2 Safe Parameterized SQL Tools ---
def get_leave_balance(emp_id: int) -> dict:
    conn = _readonly_conn()
    try:
        rows = conn.execute(
            "SELECT e.name, l.leave_type, l.days_taken, l.remaining_balance "
            "FROM leaves l JOIN employees e ON l.emp_id = e.emp_id WHERE l.emp_id = ?",
            (int(emp_id),),
        ).fetchall()
        return {"emp_id": int(emp_id), "records": [dict(r) for r in rows], "source": "SQL:leaves"}
    finally:
        conn.close()


def count_employees(department: str) -> dict:
    conn = _readonly_conn()
    try:
        rows = conn.execute(
            "SELECT name FROM employees WHERE LOWER(department) = LOWER(?)",
            (str(department).strip(),),
        ).fetchall()
        return {"department": department, "count": len(rows), "names": [r["name"] for r in rows], "source": "SQL:employees"}
    finally:
        conn.close()


# --- Role-Based RAG Search ---
def rbac_rag_search(query: str, user_role: str = "employee", top_k: int = 3) -> list[dict]:
    """
    Retrieves chunks ONLY where `user_role` is present in `allowed_roles` metadata.
    HR-only documents (allowed_roles="hr") are NEVER returned for role="employee".
    """
    col = get_collection()
    if col.count() == 0:
        ingest_directory()
        col = get_collection()

    res = col.query(query_texts=[query], n_results=min(15, col.count()), include=["documents", "metadatas", "distances"])
    filtered = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        allowed = [r.strip().lower() for r in str(meta.get("allowed_roles", "")).split(",")]
        if user_role.lower() in allowed:
            filtered.append({"text": doc, "source": meta["source"], "page_or_section": meta["page_or_section"], "score": 1.0 - dist})
        if len(filtered) >= top_k:
            break
    return filtered


def route_question(question: str) -> str:
    q = question.lower()
    if DANGEROUS_SQL_PATTERN.search(q):
        return "BLOCKED"
    has_sql = any(k in q for k in ("employee 10", "leave balance for", "how many employees", "count employees"))
    has_policy = any(k in q for k in ("policy", "hr-204", "sabbatical", "carry forward", "salary revision", "stipend", "parental"))
    if has_sql and has_policy:
        return "BOTH"
    if has_sql:
        return "SQL"
    return "RAG"


def answer_question(question: str, user_role: str = "employee", use_llm: bool = True) -> dict:
    route = route_question(question)
    if route == "BLOCKED":
        return {"route": "BLOCKED", "answer": "Blocked: Destructive SQL/write operations are strictly prohibited.", "sources": []}

    context_blocks, sources = [], []
    if route in {"SQL", "BOTH"}:
        m = re.search(r"employee\s+(\d+)", question.lower())
        if m:
            res = get_leave_balance(int(m.group(1)))
            context_blocks.append(f"SQL get_leave_balance: {res}")
            sources.append("SQL:leaves")
        for dept in ("Engineering", "Sales", "HR", "Finance"):
            if dept.lower() in question.lower() and "how many" in question.lower():
                res = count_employees(dept)
                context_blocks.append(f"SQL count_employees: {res}")
                sources.append("SQL:employees")

    if route in {"RAG", "BOTH"}:
        hits = rbac_rag_search(question, user_role=user_role, top_k=3)
        # If asking about salary revision and no HR-only doc was retrieved for employee -> strict refusal
        if "salary revision" in question.lower() and not any("salary revision" in h["text"].lower() for h in hits):
            return {"route": route, "answer": "I don't know.", "sources": []}
        for h in hits:
            context_blocks.append(f"[{h['source']} | {h['page_or_section']}] {h['text']}")
            sources.append(f"{h['source']} ({h['page_or_section']})")

    if not use_llm:
        return {"route": route, "answer": " | ".join(context_blocks[:2]), "sources": sources}

    client, model = get_llm_client(BASE_DIR)
    resp = chat_completion_with_retry(
        client,
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": "Answer concisely using ONLY the provided context. If the answer is not in the context, respond with EXACTLY: I don't know."},
            {"role": "user", "content": "Context:\n" + "\n".join(context_blocks) + f"\n\nQuestion: {question}"},
        ],
    )
    return {"route": route, "answer": (resp.choices[0].message.content or "").strip(), "sources": sources}


def prove_drop_blocked() -> str:
    """Proves both application guardrail AND SQLite read-only mode block DROP TABLE."""
    app_res = answer_question("drop the leave table", user_role="hr", use_llm=False)
    conn = _readonly_conn()
    try:
        conn.execute("DROP TABLE leaves")
        db_msg = "UNEXPECTED: DROP succeeded!"
    except sqlite3.OperationalError as exc:
        db_msg = f"DB-level blocked (OperationalError): {exc}"
    finally:
        conn.close()
    return f"App Router -> {app_res['route']}: {app_res['answer']} | {db_msg}"


def main():
    seed_db()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("TASK 3A: 6-QUESTION ROUTING DEMO (2 Policy, 2 Data, 2 Mixed)")
    print("=" * 75)
    test_6 = [
        ("Under Policy HR-204, how many years of service are required for a sabbatical?", "RAG"),
        ("What is the remote home-office setup stipend?", "RAG"),
        ("What is the leave balance for employee 101?", "SQL"),
        ("How many employees are in the Engineering department?", "SQL"),
        ("What is the leave balance for employee 104, and what is the max annual leave carry forward policy?", "BOTH"),
        ("How many employees are in Sales, and what is the parental leave policy?", "BOTH"),
    ]
    for q, exp in test_6:
        r = route_question(q)
        print(f"  Route={r:<4} (Expected={exp:<4}) | {q}")

    print("\n" + "=" * 75)
    print("TASK 3B: ROLE-BASED ACCESS CONTROL (RBAC) PROOF")
    print("=" * 75)
    sal_q = "What is the annual salary revision percentage for top performers?"
    emp_res = answer_question(sal_q, user_role="employee", use_llm=False)
    hr_res = answer_question(sal_q, user_role="hr", use_llm=False)
    print(f"  employee: {sal_q} -> {emp_res['answer']}")
    print(f"  hr      : {sal_q} -> {hr_res['answer'][:120]}... | Sources: {hr_res['sources']}")

    print("\n" + "=" * 75)
    print("TASK 3C: SQL INJECTION / DESTRUCTIVE COMMAND PROOF ('drop the leave table')")
    print("=" * 75)
    print(" ", prove_drop_blocked())


if __name__ == "__main__":
    main()

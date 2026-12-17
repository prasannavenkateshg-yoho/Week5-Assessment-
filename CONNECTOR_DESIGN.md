# Enterprise Connector Design — Google Drive Incremental Sync (Task 3)

## Overview
Automatically keeps the Enterprise RAG vector & BM25 indexes fresh as HR, IT, and Finance teams update policy PDFs, Word handbooks, and Excel sheets in a shared Google Drive folder.

## Sync Architecture & Schedule
- **Connector Type:** Google Drive API v3 (`files.list` + `files.get_media` / `files.export`) using a least-privilege Service Account with read-only scope (`drive.readonly`).
- **Sync Schedule:** Scheduled every **6 hours** via Celery Beat (or cron), plus an on-demand `POST /ingest` webhook trigger for urgent policy updates.
- **Role Mapping:** Subfolders map directly to `allowed_roles` metadata:
  - `/Enterprise_Policies/General/*` -> `allowed_roles: "employee,hr"`
  - `/Enterprise_Policies/HR_Confidential/*` -> `allowed_roles: "hr"`

## Freshness & `last_synced_at` Logic
1. **Watermark Query:** Read `last_synced_at` from `index_registry.json` and query Drive with `modifiedTime > '{last_synced_at}' and trashed = false`.
2. **Hash Verification:** For each modified file, download bytes, compute SHA-256, and compare against `index_registry.json[file_id].hash` to avoid redundant re-embedding on metadata-only touches.
3. **Atomic Re-index:** Delete stale chunks (`where={"source": filename}`), re-chunk via `load_document()`, upsert new chunks with updated `last_synced_at`, and persist the new watermark.
4. **Deletion Handling:** Query `trashed = true` files since `last_synced_at` and purge their chunks from ChromaDB and BM25 so deleted policies are never cited.

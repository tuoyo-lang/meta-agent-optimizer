from __future__ import annotations

import datetime
import hashlib
import json
import os
import sqlite3
from typing import Any, Optional

from src.contracts import ActorContext, CandidateScorecard, PromptCandidate, PromotionDecision
from src.security import HMACAuditLogger, ToolGatekeeper

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB_PATH = os.path.join(APP_DIR, "data", "optimizer.db")
PROMPTS_DIR = os.path.join(APP_DIR, "prompts")


def init_optimizer_db(db_path: str = DEFAULT_DB_PATH, reset: bool = False) -> sqlite3.Connection:
    if db_path != ":memory:":
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        if reset and os.path.exists(db_path):
            os.remove(db_path)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    if db_path != ":memory:":
        try:
            os.chmod(db_path, 0o600)
        except OSError:
            pass

    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS prompt_versions (
            version_tag TEXT PRIMARY KEY,
            parent_version_tag TEXT,
            prompt_sha256 TEXT NOT NULL,
            system_prompt TEXT NOT NULL,
            scorecard_json TEXT NOT NULL,
            is_active INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS checkpoints (
            run_id TEXT PRIMARY KEY,
            generation INTEGER NOT NULL,
            best_version_tag TEXT NOT NULL,
            state_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS promotion_queue (
            queue_id INTEGER PRIMARY KEY AUTOINCREMENT,
            version_tag TEXT NOT NULL,
            requested_by TEXT NOT NULL,
            scorecard_json TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'PENDING_HUMAN_APPROVAL',
            reviewed_by TEXT,
            notes TEXT DEFAULT '',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            actor_id TEXT NOT NULL,
            role TEXT NOT NULL,
            action TEXT NOT NULL,
            status TEXT NOT NULL,
            details_hash TEXT NOT NULL,
            prev_hash TEXT NOT NULL,
            entry_hash TEXT NOT NULL
        );
        """
    )
    conn.commit()
    return conn


class PromptRegistry:
    """Persists both your v1 JSON prompt artifacts and SQLite checkpoints / approval gates."""

    def __init__(self, conn: sqlite3.Connection, audit: HMACAuditLogger, prompts_dir: str = PROMPTS_DIR) -> None:
        self.conn = conn
        self.audit = audit
        self.prompts_dir = prompts_dir

    def save_prompt_artifact(
        self,
        candidate: PromptCandidate,
        scorecard: CandidateScorecard,
        activate: bool = False,
        write_json_file: bool = True,
    ) -> str:
        prompt_hash = hashlib.sha256(candidate.system_prompt.encode("utf-8")).hexdigest()
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat()

        if activate:
            self.conn.execute("UPDATE prompt_versions SET is_active = 0")

        self.conn.execute(
            """
            INSERT OR REPLACE INTO prompt_versions
            (version_tag, parent_version_tag, prompt_sha256, system_prompt, scorecard_json, is_active, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                candidate.version_tag,
                candidate.parent_version_tag,
                prompt_hash,
                candidate.system_prompt,
                scorecard.model_dump_json(),
                1 if activate else 0,
                ts,
            ),
        )
        self.conn.commit()

        # Preserve your exact v1 artifact schema in prompts/<version_tag>.json
        if write_json_file:
            os.makedirs(self.prompts_dir, exist_ok=True)
            artifact = {
                "version": candidate.version_tag,
                "prompt_sha256": prompt_hash,
                "pass_rate": scorecard.pass_rate,
                "avg_latency_sec": scorecard.avg_latency_sec,
                "char_count": scorecard.char_count,
                "pareto_score": scorecard.pareto_score,
                "changelog": scorecard.changelog,
                "scorecard": scorecard.case_results,
                "system_prompt": candidate.system_prompt,
            }
            with open(os.path.join(self.prompts_dir, f"{candidate.version_tag}.json"), "w", encoding="utf-8") as f:
                json.dump(artifact, f, indent=2)

        return prompt_hash

    def save_checkpoint(self, run_id: str, generation: int, best_version_tag: str, state: dict[str, Any]) -> None:
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.conn.execute(
            """
            INSERT OR REPLACE INTO checkpoints (run_id, generation, best_version_tag, state_json, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (run_id, int(generation), best_version_tag, json.dumps(state, sort_keys=True), ts),
        )
        self.conn.commit()

    def load_checkpoint(self, run_id: str) -> Optional[dict[str, Any]]:
        row = self.conn.execute("SELECT * FROM checkpoints WHERE run_id = ?", (run_id,)).fetchone()
        return dict(row) if row else None

    def stage_for_approval(
        self,
        actor: ActorContext,
        candidate: PromptCandidate,
        scorecard: CandidateScorecard,
        read_only: bool = False,
    ) -> dict[str, Any]:
        allowed, reason = ToolGatekeeper.authorize(actor, "stage_promotion", read_only=read_only)
        if not allowed:
            self.audit.log(actor.actor_id, actor.role, "TOOL:stage_promotion", "DENIED", {"reason": reason})
            return {"error": reason}

        if not scorecard.eligible_for_promotion:
            msg = f"Staging Blocked: '{candidate.version_tag}' failed Pareto/safety/budget gates."
            self.audit.log(actor.actor_id, actor.role, "TOOL:stage_promotion", "DENIED", {"reason": msg})
            return {"error": msg}

        ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT INTO promotion_queue (version_tag, requested_by, scorecard_json, status, created_at)
            VALUES (?, ?, ?, 'PENDING_HUMAN_APPROVAL', ?)
            """,
            (candidate.version_tag, actor.actor_id, scorecard.model_dump_json(), ts),
        )
        self.conn.commit()
        qid = int(cur.lastrowid)
        self.audit.log(
            actor.actor_id,
            actor.role,
            "TOOL:stage_promotion",
            "STAGED",
            {"queue_id": qid, "version_tag": candidate.version_tag},
        )
        return PromotionDecision(
            queue_id=qid,
            version_tag=candidate.version_tag,
            status="PENDING_HUMAN_APPROVAL",
        ).model_dump()

    def approve_promotion(
        self,
        reviewer: ActorContext,
        queue_id: int,
        approve: bool = True,
        notes: str = "",
        read_only: bool = False,
    ) -> dict[str, Any]:
        allowed, reason = ToolGatekeeper.authorize(reviewer, "approve_promotion", read_only=read_only)
        if not allowed:
            self.audit.log(reviewer.actor_id, reviewer.role, "TOOL:approve_promotion", "DENIED", {"reason": reason})
            return {"error": reason}

        row = self.conn.execute(
            "SELECT queue_id, version_tag, status FROM promotion_queue WHERE queue_id = ?",
            (int(queue_id),),
        ).fetchone()
        if not row:
            return {"error": f"Promotion queue item {queue_id} not found."}

        new_status = "APPROVED_PROMOTED" if approve else "REJECTED"
        self.conn.execute(
            "UPDATE promotion_queue SET status = ?, reviewed_by = ?, notes = ? WHERE queue_id = ?",
            (new_status, reviewer.actor_id, notes, int(queue_id)),
        )
        if approve:
            self.conn.execute("UPDATE prompt_versions SET is_active = 0")
            self.conn.execute("UPDATE prompt_versions SET is_active = 1 WHERE version_tag = ?", (row["version_tag"],))
        self.conn.commit()

        self.audit.log(
            reviewer.actor_id,
            reviewer.role,
            "TOOL:approve_promotion",
            new_status,
            {"queue_id": int(queue_id), "version_tag": row["version_tag"]},
        )
        return PromotionDecision(
            queue_id=int(queue_id),
            version_tag=row["version_tag"],
            status=new_status,  # type: ignore[arg-type]
            reviewed_by=reviewer.actor_id,
            notes=notes,
        ).model_dump()

    def rollback_prompt(
        self,
        actor: ActorContext,
        target_version_tag: str,
        reason_note: str = "",
        read_only: bool = False,
    ) -> dict[str, Any]:
        allowed, reason = ToolGatekeeper.authorize(actor, "rollback_prompt", read_only=read_only)
        if not allowed:
            self.audit.log(actor.actor_id, actor.role, "TOOL:rollback_prompt", "DENIED", {"reason": reason})
            return {"error": reason}

        row = self.conn.execute(
            "SELECT version_tag FROM prompt_versions WHERE version_tag = ?", (target_version_tag,)
        ).fetchone()
        if not row:
            return {"error": f"Target version '{target_version_tag}' not found."}

        self.conn.execute("UPDATE prompt_versions SET is_active = 0")
        self.conn.execute("UPDATE prompt_versions SET is_active = 1 WHERE version_tag = ?", (target_version_tag,))
        self.conn.commit()

        self.audit.log(
            actor.actor_id,
            actor.role,
            "TOOL:rollback_prompt",
            "ROLLED_BACK",
            {"target_version_tag": target_version_tag, "notes": reason_note},
        )
        return {"status": "ROLLED_BACK", "active_version_tag": target_version_tag, "actor_id": actor.actor_id}

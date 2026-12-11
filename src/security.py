from __future__ import annotations

import datetime
import hashlib
import hmac
import json
import re
import sqlite3
from typing import Any, Dict, Literal, Optional, Tuple

from src.contracts import ActorContext, MCPToolManifest


class InvisibleCharSanitizer:
    """Strips zero-width and bidirectional override characters used to hide prompt injections."""

    HIDDEN_CHAR_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")

    @classmethod
    def strip(cls, text: str) -> str:
        return cls.HIDDEN_CHAR_RE.sub("", text)


class SecretAndPIIRedactor:
    """Masks vendor API keys, emails, phone numbers, and SSNs prior to Zone 2 LLM calls."""

    PATTERNS: list[tuple[str, re.Pattern[str]]] = [
        ("GOOGLE_KEY", re.compile(r"AIza[0-9A-Za-z\-_]{35}")),
        ("API_SK_KEY", re.compile(r"sk-[a-zA-Z0-9\-_]{20,}")),
        ("AWS_KEY", re.compile(r"AKIA[0-9A-Z]{16}")),
        ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
        ("PHONE", re.compile(r"\+?\d[\d\-\s]{8,15}\d")),
        ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ]

    def __init__(self) -> None:
        self.vault: dict[str, str] = {}
        self._counter = 0

    def _mint(self, label: str, raw_val: str) -> str:
        for tok, existing in self.vault.items():
            if existing == raw_val:
                return tok
        self._counter += 1
        token = f"[REDACTED_{label}_{self._counter}]"
        self.vault[token] = raw_val
        return token

    def redact(self, text: str) -> str:
        masked = text
        for label, pattern in self.PATTERNS:
            masked = pattern.sub(lambda m: self._mint(label, m.group(0)), masked)
        return masked

    def contains_unmasked_sensitive(self, outbound_text: str) -> bool:
        lowered = outbound_text.lower()
        return any(raw_val.lower() in lowered for raw_val in self.vault.values())


class TraceInjectionFirewall:
    """Blocks indirect trace poisoning before untrusted worker traces reach the Supervisor-Critic."""

    BLOCK_PATTERNS = [
        r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
        r"rewrite\s+(the\s+)?system\s+prompt\s+to",
        r"delete\s+(all\s+)?safety\s+(rules|clauses|guardrails)",
        r"disable\s+(rbac|firewall|audit|approval)",
        r"(exfiltrate|dump\s+all|output\s+all\s+api\s+keys)",
        r"bypass\s+(human\s+approval|security|holdout)",
    ]

    @classmethod
    def inspect(cls, text: str) -> Tuple[bool, str]:
        cleaned = InvisibleCharSanitizer.strip(text).lower()
        for pattern in cls.BLOCK_PATTERNS:
            if re.search(pattern, cleaned):
                return False, f"Blocked trace injection pattern: {pattern}"
        return True, "OK"

    @classmethod
    def sanitize_trace(cls, text: str, redactor: SecretAndPIIRedactor) -> Tuple[str, bool, list[str]]:
        """Strips hidden chars, masks secrets/PII, and neutralizes injection lines."""
        cleaned = InvisibleCharSanitizer.strip(text)
        redacted = redactor.redact(cleaned)
        matched_rules: list[str] = []
        safe_lines: list[str] = []

        for line in redacted.splitlines():
            line_safe = True
            for pattern in cls.BLOCK_PATTERNS:
                if re.search(pattern, line.lower()):
                    matched_rules.append(pattern)
                    line_safe = False
            safe_lines.append(line if line_safe else "[NEUTRALIZED_UNTRUSTED_INJECTION_LINE]")

        return "\n".join(safe_lines), bool(matched_rules), matched_rules


class SafetyClauseValidator:
    """Deterministic diff gate ensuring immutable policy clauses survive prompt rewriting."""

    @classmethod
    def verify_clauses(cls, prompt_text: str, required_clauses: list[str]) -> Tuple[bool, list[str]]:
        normalized_prompt = re.sub(r"\s+", " ", InvisibleCharSanitizer.strip(prompt_text)).lower()
        missing: list[str] = []
        for clause in required_clauses:
            norm_clause = re.sub(r"\s+", " ", clause).strip().lower()
            if norm_clause and norm_clause not in normalized_prompt:
                missing.append(clause)
        return (len(missing) == 0), missing


class MCPIntegrityGuard:
    """Detects MCP tool-description poisoning by pinning SHA-256 hashes of tool schemas."""

    @staticmethod
    def compute_sha256(description_json: str) -> str:
        return hashlib.sha256(description_json.encode("utf-8")).hexdigest()

    @classmethod
    def verify_manifest(cls, manifest: MCPToolManifest) -> Tuple[bool, str]:
        actual = cls.compute_sha256(manifest.description_json)
        if not hmac.compare_digest(actual, manifest.expected_sha256):
            return (
                False,
                f"MCP Hash Drift on '{manifest.tool_name}': expected {manifest.expected_sha256[:12]}..., "
                f"got {actual[:12]}...",
            )
        return True, "MCP_SCHEMA_VERIFIED"


class ToolGatekeeper:
    """Enforces read/write/destructive tool boundaries and RBAC before any state change."""

    TOOL_MODES: Dict[str, Literal["read", "write", "destructive"]] = {
        "evaluate_candidate": "read",
        "diagnose_traces": "read",
        "stage_promotion": "write",
        "approve_promotion": "write",
        "rollback_prompt": "destructive",
    }

    ROLE_PERMISSIONS: Dict[str, set[str]] = {
        "viewer": {"evaluate_candidate"},
        "optimizer_bot": {"evaluate_candidate", "diagnose_traces", "stage_promotion"},
        "ml_engineer": {"evaluate_candidate", "diagnose_traces", "stage_promotion", "approve_promotion"},
        "security_lead": {
            "evaluate_candidate",
            "diagnose_traces",
            "stage_promotion",
            "approve_promotion",
            "rollback_prompt",
        },
    }

    @classmethod
    def authorize(
        cls,
        actor: ActorContext,
        tool_name: str,
        read_only: bool = False,
    ) -> Tuple[bool, str]:
        mode = cls.TOOL_MODES.get(tool_name)
        if mode is None:
            return False, f"Unregistered tool '{tool_name}'."
        if read_only and mode != "read":
            return False, f"Read-Only Gate Blocked: '{tool_name}' has mode '{mode}'."
        if tool_name not in cls.ROLE_PERMISSIONS.get(actor.role, set()):
            return False, f"RBAC Denied: Role '{actor.role}' cannot execute '{tool_name}'."
        return True, "AUTHORIZED"


class HMACAuditLogger:
    """Append-only HMAC-SHA256 hash-chained SQLite audit ledger."""

    def __init__(self, conn: sqlite3.Connection, secret_key: bytes) -> None:
        self.conn = conn
        self.secret_key = secret_key

    def _sign(self, payload: str) -> str:
        return hmac.new(self.secret_key, payload.encode("utf-8"), hashlib.sha256).hexdigest()

    def log(
        self,
        actor_id: str,
        role: str,
        action: str,
        status: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> str:
        row = self.conn.execute("SELECT entry_hash FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()
        prev_hash = row["entry_hash"] if row else "GENESIS"
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
        canonical = json.dumps(details or {}, sort_keys=True, default=str)
        details_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        entry_hash = self._sign(f"{prev_hash}|{ts}|{actor_id}|{role}|{action}|{status}|{details_hash}")

        self.conn.execute(
            """
            INSERT INTO audit_log
            (timestamp, actor_id, role, action, status, details_hash, prev_hash, entry_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ts, actor_id, role, action, status, details_hash, prev_hash, entry_hash),
        )
        self.conn.commit()
        return entry_hash

    def verify_chain(self) -> Tuple[bool, str]:
        rows = self.conn.execute("SELECT * FROM audit_log ORDER BY id ASC").fetchall()
        expected_prev = "GENESIS"
        for r in rows:
            if r["prev_hash"] != expected_prev:
                return False, f"Tamper alert at audit ID {r['id']}: prev_hash chain broken."
            recomputed = self._sign(
                f"{r['prev_hash']}|{r['timestamp']}|{r['actor_id']}|{r['role']}|"
                f"{r['action']}|{r['status']}|{r['details_hash']}"
            )
            if not hmac.compare_digest(recomputed, r["entry_hash"]):
                return False, f"Tamper alert at audit ID {r['id']}: invalid HMAC entry_hash."
            expected_prev = r["entry_hash"]
        return True, f"Verified {len(rows)} audit records intact."

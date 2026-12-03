"""SQLite 持久层：拆页版次与引文。

设计要点
--------
* 版次（revision）只追加不改写：每次馆员重拆都新增一行，旧版次原样保留，
  因此旧版次上发出去的页图地址永远可打开。
* 引文（citation）保存**原图坐标**（orig_box），并记录取号时的版次与页内
  框，仅作溯源；查号一律按现行版次重新映射。
* 写操作串行化（进程内锁 + WAL），读操作走独立连接。
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS revisions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    revision_no  INTEGER NOT NULL UNIQUE,
    rotation     INTEGER NOT NULL,
    cuts         TEXT NOT NULL,           -- JSON 数组，旋转后图上的竖切线
    cut_windows  TEXT NOT NULL DEFAULT '[]',  -- JSON 数组，各刀 {planned,lo,hi}（自动拆页溯源）
    min_page_width INTEGER,               -- 自动拆页的最小页宽；手工版次为 NULL
    note         TEXT NOT NULL DEFAULT '',
    created_at   TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS citations (
    id              TEXT PRIMARY KEY,     -- 固定引文号，如 CIT-000001
    seq             INTEGER NOT NULL UNIQUE,
    orig_box        TEXT NOT NULL,        -- JSON [x0,y0,x1,y1]，原图坐标
    revision_id     INTEGER NOT NULL,     -- 取号时的版次（溯源用）
    page_no         INTEGER NOT NULL,     -- 取号时的页号
    page_box        TEXT NOT NULL,        -- 取号时的页内像素框
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (revision_id) REFERENCES revisions (id)
);
"""


class Database:
    def __init__(self, db_path: str):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._write_lock, self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(SCHEMA)
            # 兼容旧库：缺列时补列，旧版次 cut_windows 保持空数组、min_page_width 为 NULL
            columns = {
                r["name"] for r in conn.execute("PRAGMA table_info(revisions)").fetchall()
            }
            if "cut_windows" not in columns:
                conn.execute(
                    "ALTER TABLE revisions ADD COLUMN cut_windows TEXT NOT NULL DEFAULT '[]'"
                )
            if "min_page_width" not in columns:
                conn.execute("ALTER TABLE revisions ADD COLUMN min_page_width INTEGER")

    # ---------------- 版次 ----------------

    def create_revision(
        self,
        rotation: int,
        cuts: List[int],
        note: str,
        cut_windows: Optional[List[Dict[str, int]]] = None,
        min_page_width: Optional[int] = None,
    ) -> Dict[str, Any]:
        """追加新版次；调用方须已持有版次写路径的串行权（见 main 的 _revision_lock）。"""
        with self._write_lock, self._connect() as conn:
            row = conn.execute("SELECT COALESCE(MAX(revision_no), 0) AS m FROM revisions").fetchone()
            next_no = row["m"] + 1
            cur = conn.execute(
                """INSERT INTO revisions
                   (revision_no, rotation, cuts, cut_windows, min_page_width, note)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    next_no,
                    rotation,
                    json.dumps(cuts),
                    json.dumps(cut_windows or []),
                    min_page_width,
                    note,
                ),
            )
            return self.get_revision(conn, cur.lastrowid)  # type: ignore[arg-type]

    def next_citation_seq(self) -> int:
        """当前已发放的最大引文序号（0 表示尚未发放；纯读，用于发布前取快照）。"""
        with self._connect() as conn:
            row = conn.execute("SELECT COALESCE(MAX(seq), 0) AS m FROM citations").fetchone()
            return int(row["m"])

    @staticmethod
    def get_revision(conn: sqlite3.Connection, revision_id: int) -> Optional[Dict[str, Any]]:
        row = conn.execute(
            "SELECT * FROM revisions WHERE id = ?", (revision_id,)
        ).fetchone()
        return _revision_row_to_dict(row) if row else None

    def get_revision_by_id(self, revision_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            return self.get_revision(conn, revision_id)

    def list_revisions(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM revisions ORDER BY revision_no").fetchall()
            return [_revision_row_to_dict(r) for r in rows]

    def get_latest_revision(self) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM revisions ORDER BY revision_no DESC LIMIT 1"
            ).fetchone()
            return _revision_row_to_dict(row) if row else None

    # ---------------- 引文 ----------------

    def create_citation(
        self,
        orig_box: List[int],
        revision_id: int,
        page_no: int,
        page_box: List[int],
    ) -> Dict[str, Any]:
        # 引用与版次发布共用外部串行锁（app.main._write_lock），保持引文序号
        # 与发布快照一致；此处再取内部库锁，避免并发进程内写。
        with self._write_lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT COALESCE(MAX(seq), 0) AS m FROM citations").fetchone()
            next_seq = row["m"] + 1
            citation_id = f"CIT-{next_seq:06d}"
            conn.execute(
                """INSERT INTO citations
                   (id, seq, orig_box, revision_id, page_no, page_box)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    citation_id,
                    next_seq,
                    json.dumps(orig_box),
                    revision_id,
                    page_no,
                    json.dumps(page_box),
                ),
            )
            conn.commit()
            return self.get_citation(conn, citation_id)  # type: ignore[arg-type]

    @staticmethod
    def get_citation(conn: sqlite3.Connection, citation_id: str) -> Optional[Dict[str, Any]]:
        row = conn.execute(
            "SELECT * FROM citations WHERE id = ?", (citation_id,)
        ).fetchone()
        if not row:
            return None
        return {
            "citation_id": row["id"],
            "orig_box": json.loads(row["orig_box"]),
            "revision_id": row["revision_id"],
            "page_no": row["page_no"],
            "page_box": json.loads(row["page_box"]),
            "created_at": row["created_at"],
        }

    def get_citation_by_id(self, citation_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            return self.get_citation(conn, citation_id)

    def list_citations(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, revision_id, page_no FROM citations ORDER BY seq"
            ).fetchall()
            return [
                {
                    "citation_id": r["id"],
                    "taken_at_revision_id": r["revision_id"],
                    "taken_at_page_no": r["page_no"],
                }
                for r in rows
            ]

    def list_citation_orig_boxes(self, upto_seq: int) -> List[List[int]]:
        """序号 <= upto_seq 的全部已登记引文原图框（快照，按取号顺序）。"""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT orig_box FROM citations WHERE seq <= ? ORDER BY seq",
                (upto_seq,),
            ).fetchall()
            return [json.loads(r["orig_box"]) for r in rows]


def _revision_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "revision_no": row["revision_no"],
        "rotation": row["rotation"],
        "cuts": json.loads(row["cuts"]),
        "cut_windows": json.loads(row["cut_windows"] or "[]"),
        "min_page_width": row["min_page_width"],
        "note": row["note"],
        "created_at": row["created_at"],
    }

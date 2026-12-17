"""Version-scoped video evidence, immutable JSON artifacts and Phase 2 catalog views."""
import hashlib
import json
import math
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from tools.path_utils import OUTPUT_ROOT


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


class VideoMemory:
    def __init__(self, root=OUTPUT_ROOT):
        self.root = Path(root)
        self.folder = self.root / "memory"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.db = self.folder / "memory.sqlite"
        with closing(sqlite3.connect(self.db)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS evidence(
                    id TEXT PRIMARY KEY, video TEXT, match_key TEXT, status TEXT, record TEXT);
                CREATE INDEX IF NOT EXISTS exact_match ON evidence(video,match_key,status);
                CREATE TABLE IF NOT EXISTS links(id TEXT, task TEXT, PRIMARY KEY(id,task));
                CREATE TABLE IF NOT EXISTS artifacts(video TEXT, ref TEXT, PRIMARY KEY(video,ref));
                CREATE TABLE IF NOT EXISTS catalogs(video TEXT, id TEXT, PRIMARY KEY(video,id));
                CREATE TABLE IF NOT EXISTS globals(video TEXT PRIMARY KEY, metadata TEXT);
            """)

    def offload(self, video, value):
        data = encode(value)
        ref = digest(data)
        path = self.folder / ref
        if not path.exists():
            temp = self.folder / uuid4().hex
            temp.write_bytes(data)
            temp.replace(path)
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("INSERT OR IGNORE INTO artifacts VALUES(?,?)", (video, ref))
        return ref

    def artifact(self, video, ref):
        with closing(sqlite3.connect(self.db)) as db:
            if not db.execute("SELECT 1 FROM artifacts WHERE video=? AND ref=?", (video, ref)).fetchone():
                raise KeyError(ref)
        data = (self.folder / ref).read_bytes()
        if digest(data) != ref:
            raise ValueError("Artifact checksum mismatch")
        return json.loads(data)

    def put(self, video, task, source_tool, query, bounds, model, config, status,
            observation, media, raw):
        start, end = bounds
        if bounds != [None,None] and (not all(isinstance(t,(float,int)) and math.isfinite(t) for t in bounds) or not 0 <= start <= end):
            raise ValueError("Invalid source interval")
        if status not in {"candidate","observed","uncertain","rejected","error"}:
            raise ValueError("Invalid evidence status")
        if not video or not task or not query or not source_tool or (status == "rejected" and not config):
            raise ValueError("Missing provenance")
        match = self.match_key(source_tool, query, bounds, model, config)
        ref = self.offload(video, raw)
        row = dict(video_id=video, source_tool=source_tool, query=query, start_seconds=start,
                   end_seconds=end, model=model, observation_config=config, verification_status=status,
                   observation=observation, artifact_refs=media, raw_ref=ref)
        eid = digest(encode(row))
        row.update(evidence_id=eid, created_at=datetime.now(timezone.utc).isoformat())
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("INSERT OR IGNORE INTO evidence VALUES(?,?,?,?,?)",
                       (eid, video, match, status, encode(row)))
            db.execute("INSERT OR IGNORE INTO links VALUES(?,?)", (eid, task))
        return eid

    @staticmethod
    def match_key(tool, query, bounds, model, config):
        return digest(encode([tool, query, [float(t) if t is not None else None for t in bounds], model, config]))

    def lookup(self, video, task, tool, query, bounds, model, config):
        match = self.match_key(tool, query, bounds, model, config)
        with closing(sqlite3.connect(self.db)) as db, db:
            rows = db.execute("SELECT id,status FROM evidence WHERE video=? AND match_key=?",
                              (video, match)).fetchall()
            if len(rows) != 1 or rows[0][1] != "observed":
                return None
            eid = rows[0][0]
            db.execute("INSERT OR IGNORE INTO links VALUES(?,?)", (eid, task))
            return eid

    def link(self, video, eid, task):
        with closing(sqlite3.connect(self.db)) as db, db:
            linked = db.execute("INSERT OR IGNORE INTO links SELECT id,? FROM evidence WHERE video=? AND id=?",
                                (task,video,eid))
            if not linked.rowcount:
                self.read(video,eid)

    def read(self, video, eid):
        with closing(sqlite3.connect(self.db)) as db:
            row = db.execute("SELECT record FROM evidence WHERE video=? AND id=?", (video,eid)).fetchone()
            if row is None:
                raise KeyError(eid)
            return dict(json.loads(row[0]), related_task_ids=[r[0] for r in db.execute(
                "SELECT task FROM links WHERE id=? ORDER BY task",(eid,))])

    def global_memory(self, video, metadata=None):
        with closing(sqlite3.connect(self.db)) as db, db:
            if metadata is not None:
                db.execute("INSERT OR REPLACE INTO globals VALUES(?,?)",(video,encode(metadata)))
            row = db.execute("SELECT metadata FROM globals WHERE video=?",(video,)).fetchone()
            indexes = [r[0] for r in db.execute("SELECT id FROM catalogs WHERE video=?",(video,))]
            coverage = db.execute("SELECT status,count(*) FROM evidence WHERE video=? GROUP BY status",
                                  (video,)).fetchall()
        return dict(video_id=video, metadata=json.loads(row[0]) if row else {}, index_refs=indexes, evidence_counts=dict(coverage))

    def segments(self, video, index_id):
        if len(index_id)!=64 or any(c not in '0123456789abcdef' for c in index_id):
            raise ValueError("Invalid index reference")
        catalog = json.loads((self.root / "segment_indexes" / (index_id+".json")).read_bytes())
        if catalog["config"]["video_id"] != video:
            raise KeyError(index_id)
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("INSERT OR IGNORE INTO catalogs VALUES(?,?)",(video,index_id))
        return catalog["segments"]

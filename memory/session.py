"""Session directory for native LangGraph threads. Each source version has isolated graph state."""
import sqlite3
from contextlib import closing
from uuid import uuid4

from memory.video import VideoMemory


class SessionMemory:
    def __init__(self, store: VideoMemory):
        self.db = store.db
        with closing(sqlite3.connect(self.db)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS threads(session TEXT,video TEXT,thread TEXT, PRIMARY KEY(session,video));
                CREATE TABLE IF NOT EXISTS current_session(session TEXT PRIMARY KEY,video TEXT,path TEXT);
            """)

    def current(self, session):
        with closing(sqlite3.connect(self.db)) as db:
            return db.execute("SELECT video,path,thread FROM current_session JOIN threads USING(session,video) "
                              "WHERE session=?", (session,)).fetchone()

    def activate(self, session, video, path):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("INSERT OR IGNORE INTO threads VALUES(?,?,?)",(session,video,uuid4().hex))
            db.execute("INSERT OR REPLACE INTO current_session VALUES(?,?,?)",(session,video,path))

    def threads(self, session):
        with closing(sqlite3.connect(self.db)) as db:
            return [r[0] for r in db.execute("SELECT thread FROM threads WHERE session=?",(session,))]

    def forget(self, session):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("DELETE FROM threads WHERE session=?",(session,))
            db.execute("DELETE FROM current_session WHERE session=?",(session,))

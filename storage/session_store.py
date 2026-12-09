
from datetime import datetime, timezone
from pathlib import Path

import aiosqlite


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class SessionStore:

    def __init__(self, db_path):

        self.db_path = Path(db_path)

        self.conn = None

    async def initialize(self):

        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.conn = await aiosqlite.connect(
            str(self.db_path)
        )

        self.conn.row_factory = aiosqlite.Row

        await self.conn.execute(
            "PRAGMA journal_mode=WAL"
        )

        await self.conn.execute(
            "PRAGMA busy_timeout=5000"
        )

        await self.conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL UNIQUE,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        await self.conn.commit()

    async def close(self):

        if self.conn is not None:

            await self.conn.close()

            self.conn = None

    async def create(
        self,
        session_id,
        thread_id,
        title="New Chat"
    ):

        now = utc_now()

        await self.conn.execute("""
            INSERT INTO sessions (
                session_id,
                thread_id,
                title,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            session_id,
            thread_id,
            title,
            now,
            now
        ))

        await self.conn.commit()

        return await self.get(session_id)

    async def get(self, session_id):

        async with self.conn.execute("""
            SELECT *
            FROM sessions
            WHERE session_id = ?
        """, (session_id,)) as cursor:

            row = await cursor.fetchone()

        return dict(row) if row else None

    async def list_sessions(self):

        async with self.conn.execute("""
            SELECT *
            FROM sessions
            ORDER BY updated_at DESC
        """) as cursor:

            rows = await cursor.fetchall()

        return [
            dict(row)
            for row in rows
        ]

    async def count(self):

        async with self.conn.execute("""
            SELECT COUNT(*)
            FROM sessions
        """) as cursor:

            row = await cursor.fetchone()

        return row[0]

    async def touch(self, session_id):

        await self.conn.execute("""
            UPDATE sessions
            SET updated_at = ?
            WHERE session_id = ?
        """, (
            utc_now(),
            session_id
        ))

        await self.conn.commit()

    async def rename(
        self,
        session_id,
        title
    ):

        await self.conn.execute("""
            UPDATE sessions
            SET title = ?,
                updated_at = ?
            WHERE session_id = ?
        """, (
            title,
            utc_now(),
            session_id
        ))

        await self.conn.commit()

        return await self.get(session_id)

    async def update_thread(
        self,
        session_id,
        thread_id
    ):

        await self.conn.execute("""
            UPDATE sessions
            SET thread_id = ?,
                updated_at = ?
            WHERE session_id = ?
        """, (
            thread_id,
            utc_now(),
            session_id
        ))

        await self.conn.commit()

    async def delete(self, session_id):

        cursor = await self.conn.execute("""
            DELETE FROM sessions
            WHERE session_id = ?
        """, (session_id,))

        deleted = cursor.rowcount > 0

        await cursor.close()

        await self.conn.commit()

        return deleted

"""Local API integration with a real stdio owner and isolated SQLite files."""
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from api import main


class DeploymentHealth(unittest.TestCase):
    def test_lifespan_and_readiness(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.multiple(main, DATABASE_ROOT=root, SESSION_DB=root / "sessions.db",
                                CHECKPOINT_DB=root / "checkpoints.db"):
                with TestClient(main.app) as client:
                    service = main.app.state.agent_service
                    self.assertEqual(client.get("/health/live").status_code, 200)
                    self.assertEqual(client.get("/health/ready").status_code, 200)
                    self.assertEqual(client.get("/health").json()["registered_tools"], 10)
                    created = client.post("/api/sessions")
                    self.assertEqual(created.status_code, 201)
                    sid = created.json()["session_id"]
                    for age, connected, expected in [(1, True, 200), (181, True, 503), (0, False, 503)]:
                        snapshot = dict(status="busy", connected=connected, last_verified=time.time()-age)
                        with patch.object(service.mcp_manager, "health", AsyncMock(return_value=snapshot)):
                            self.assertEqual(client.get("/health/ready").status_code, expected)
                    with patch.object(service.session_store, "count", AsyncMock(side_effect=main.sqlite3.Error)):
                        self.assertEqual(client.get("/health/ready").status_code, 503)
                        self.assertEqual(client.get("/health/live").status_code, 200)
                self.assertIsNone(service.session_store.conn)
                self.assertTrue(service.mcp_manager.owner is None or service.mcp_manager.owner.done())
                with TestClient(main.app) as client:
                    self.assertEqual(client.get(f"/api/sessions/{sid}").json()["session_id"], sid)


if __name__ == "__main__":
    unittest.main()

"""The Alembic migration must create exactly the schema the ORM models describe."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _alembic(args: list[str], db_url: str) -> subprocess.CompletedProcess:
    import os

    env = {**os.environ, "DATABASE_URL": db_url}
    return subprocess.run([sys.executable, "-m", "alembic", *args], cwd=ROOT, env=env, capture_output=True,
                          text=True, timeout=120)


def test_migrations_upgrade_match_models_and_downgrade(tmp_path):
    url = f"sqlite:///{(tmp_path / 'mig.db').as_posix()}"
    up = _alembic(["upgrade", "head"], url)
    assert up.returncode == 0, up.stderr
    check = _alembic(["check"], url)
    assert check.returncode == 0, check.stdout + check.stderr
    down = _alembic(["downgrade", "base"], url)
    assert down.returncode == 0, down.stderr

from app.core.config import Settings
from app.core.security import hash_password, verify_password
from tests.conftest import register


def test_password_hashing_uses_argon2():
    h = hash_password("correct horse 1")
    assert h.startswith("$argon2id$")
    assert verify_password("correct horse 1", h)
    assert not verify_password("wrong", h)


def test_register_returns_token_and_user(client):
    r = client.post("/api/auth/register",
                    json={"email": "New.User@Example.com", "password": "abc12345", "full_name": "  New   User "})
    assert r.status_code == 201
    body = r.json()
    assert body["token_type"] == "bearer"
    assert body["user"]["email"] == "new.user@example.com"
    assert body["user"]["full_name"] == "New User"
    assert "password" not in str(body).lower().replace("password_", "")


def test_register_duplicate_email_conflict(client):
    register(client, email="dup@example.com")
    r = client.post("/api/auth/register", json={"email": "DUP@example.com", "password": "abc12345", "full_name": "X"})
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "email_taken"


def test_register_validation_errors(client):
    r = client.post("/api/auth/register", json={"email": "not-an-email", "password": "abc12345", "full_name": "X"})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_error"
    r = client.post("/api/auth/register", json={"email": "a@example.com", "password": "short1", "full_name": "X"})
    assert r.status_code == 422
    r = client.post("/api/auth/register", json={"email": "a@example.com", "password": "onlyletters", "full_name": "X"})
    assert r.status_code == 422


def test_login_and_me(client):
    register(client, email="login@example.com", password="pass1234")
    r = client.post("/api/auth/login", json={"email": "LOGIN@example.com", "password": "pass1234"})
    assert r.status_code == 200
    token = r.json()["access_token"]
    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["email"] == "login@example.com"


def test_login_wrong_password_and_unknown_user(client):
    register(client, email="x@example.com", password="pass1234")
    r1 = client.post("/api/auth/login", json={"email": "x@example.com", "password": "nope1234"})
    r2 = client.post("/api/auth/login", json={"email": "ghost@example.com", "password": "nope1234"})
    assert r1.status_code == r2.status_code == 401
    assert r1.json()["error"]["message"] == r2.json()["error"]["message"]  # no user enumeration


def test_protected_routes_require_token(client):
    assert client.get("/api/podcasts").status_code == 401
    assert client.get("/api/auth/me", headers={"Authorization": "Bearer garbage"}).status_code == 401


def test_password_change_revokes_old_tokens(client):
    headers = register(client, email="pw@example.com", password="oldpass123")
    r = client.post("/api/users/me/password", headers=headers,
                    json={"current_password": "oldpass123", "new_password": "newpass456"})
    assert r.status_code == 200
    new_headers = {"Authorization": f"Bearer {r.json()['access_token']}"}
    assert client.get("/api/auth/me", headers=headers).status_code == 401
    assert client.get("/api/auth/me", headers=new_headers).status_code == 200
    assert client.post("/api/auth/login", json={"email": "pw@example.com", "password": "newpass456"}).status_code == 200


def test_password_change_requires_current_password(client, auth):
    r = client.post("/api/users/me/password", headers=auth,
                    json={"current_password": "wrong-one1", "new_password": "newpass456"})
    assert r.status_code == 400


def test_logout_everywhere(client, auth):
    assert client.post("/api/auth/logout", headers=auth).status_code == 204
    assert client.get("/api/auth/me", headers=auth).status_code == 401


def test_login_rate_limit(tmp_path):
    from fastapi.testclient import TestClient

    from app.main import create_app

    settings = Settings(environment="test", database_url=f"sqlite:///{(tmp_path / 'rl.db').as_posix()}",
                        local_storage_dir=str(tmp_path / "s"), run_worker_in_process=False,
                        auth_rate_limit_per_minute=3)
    with TestClient(create_app(settings)) as c:
        codes = [c.post("/api/auth/login", json={"email": "a@example.com", "password": "x1234567"}).status_code
                 for _ in range(5)]
    assert codes[:3] == [401, 401, 401]
    assert codes[3] == 429


def test_profile_and_settings(client, auth):
    r = client.patch("/api/users/me", headers=auth, json={"full_name": "Renamed Person"})
    assert r.status_code == 200 and r.json()["full_name"] == "Renamed Person"
    r = client.get("/api/users/me/settings", headers=auth)
    assert r.json() == {"theme": "system", "summary_language": "auto", "playback_rate": 1.0}
    r = client.put("/api/users/me/settings", headers=auth, json={"theme": "dark", "playback_rate": 1.5})
    assert r.json()["theme"] == "dark" and r.json()["playback_rate"] == 1.5
    assert client.put("/api/users/me/settings", headers=auth, json={"playback_rate": 9}).status_code == 422


def test_delete_account(client):
    headers = register(client, email="del@example.com", password="pass1234")
    assert client.request("DELETE", "/api/users/me", headers=headers, json={"password": "wrong123"}).status_code == 400
    assert client.request("DELETE", "/api/users/me", headers=headers, json={"password": "pass1234"}).status_code == 204
    assert client.post("/api/auth/login", json={"email": "del@example.com", "password": "pass1234"}).status_code == 401


def test_production_requires_strong_secret():
    import pytest

    with pytest.raises(ValueError):
        Settings(environment="production", jwt_secret="short")

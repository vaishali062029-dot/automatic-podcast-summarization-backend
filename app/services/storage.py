"""Object storage abstraction: local filesystem (development) and S3-compatible (Cloudflare R2)."""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Protocol

from app.core.config import Settings
from app.core.security import create_media_token

logger = logging.getLogger(__name__)


class Storage(Protocol):
    def save_file(self, key: str, path: str | Path, content_type: str | None = None) -> None: ...
    def download_to(self, key: str, dest: str | Path) -> None: ...
    def delete(self, key: str) -> None: ...
    def exists(self, key: str) -> bool: ...
    def playback_url(self, key: str) -> str: ...
    def remote_url(self, key: str) -> str | None:
        """A URL external providers (e.g. Deepgram) can fetch directly, or None if not reachable."""
        ...


class LocalStorage:
    def __init__(self, settings: Settings):
        self.root = Path(settings.local_storage_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.settings = settings

    def path_for(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if self.root not in path.parents:
            raise ValueError("Invalid storage key")
        return path

    def save_file(self, key: str, path: str | Path, content_type: str | None = None) -> None:
        dest = self.path_for(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)

    def download_to(self, key: str, dest: str | Path) -> None:
        shutil.copyfile(self.path_for(key), dest)

    def delete(self, key: str) -> None:
        try:
            os.remove(self.path_for(key))
        except FileNotFoundError:
            pass

    def exists(self, key: str) -> bool:
        return self.path_for(key).is_file()

    def playback_url(self, key: str) -> str:
        token = create_media_token(
            storage_key=key, secret=self.settings.jwt_secret, expires_seconds=self.settings.media_url_ttl_seconds
        )
        return f"{self.settings.public_base_url.rstrip('/')}/api/media/{token}"

    def remote_url(self, key: str) -> str | None:
        return None  # localhost files are not reachable by external providers


class S3Storage:
    def __init__(self, settings: Settings):
        import boto3
        from botocore.config import Config

        self.settings = settings
        self.bucket = settings.s3_bucket
        self.client = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint_url,
            aws_access_key_id=settings.s3_access_key_id,
            aws_secret_access_key=settings.s3_secret_access_key,
            region_name=settings.s3_region,
            config=Config(signature_version="s3v4", retries={"max_attempts": 5, "mode": "standard"}),
        )

    def save_file(self, key: str, path: str | Path, content_type: str | None = None) -> None:
        extra = {"ContentType": content_type} if content_type else None
        self.client.upload_file(str(path), self.bucket, key, ExtraArgs=extra)

    def download_to(self, key: str, dest: str | Path) -> None:
        self.client.download_file(self.bucket, key, str(dest))

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=key)

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError:
            return False

    def _presign(self, key: str) -> str:
        return self.client.generate_presigned_url(
            "get_object", Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=self.settings.media_url_ttl_seconds
        )

    def playback_url(self, key: str) -> str:
        return self._presign(key)

    def remote_url(self, key: str) -> str | None:
        return self._presign(key)


def create_storage(settings: Settings) -> Storage:
    if settings.storage_backend == "s3":
        return S3Storage(settings)
    return LocalStorage(settings)

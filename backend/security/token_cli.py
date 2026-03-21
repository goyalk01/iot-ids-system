"""CLI utility to mint expiring IDS API tokens."""

from __future__ import annotations

import argparse
import os

from backend.security.auth import issue_token


def main() -> None:
    parser = argparse.ArgumentParser(description="Issue expiring IDS API token")
    parser.add_argument("--subject", required=True, help="Token subject, e.g. analyst1")
    parser.add_argument("--role", default="viewer", choices=["viewer", "admin"], help="Token role")
    parser.add_argument("--ttl", type=int, default=3600, help="TTL in seconds")
    parser.add_argument("--secret", default="", help="HMAC secret; defaults to IDS_API_SECRET env var")
    args = parser.parse_args()

    secret = args.secret or os.getenv("IDS_API_SECRET", "")
    if not secret:
        raise SystemExit("Missing secret. Provide --secret or set IDS_API_SECRET")

    token = issue_token(subject=args.subject, role=args.role, ttl_seconds=args.ttl, secret=secret)
    print(token)


if __name__ == "__main__":
    main()

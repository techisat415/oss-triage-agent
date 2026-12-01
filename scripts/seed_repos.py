from src.ingestion.sync_worker import sync_repo

TARGET_REPOS = [
    ("prometheus", "prometheus"),
    ("etcd-io", "etcd"),
    ("grafana", "loki"),
    ("redis", "redis"),
    ("tokio-rs", "tokio"),
    ("fastapi", "fastapi"),
    ("pydantic", "pydantic"),
    ("vercel", "next.js"),
    ("vitejs", "vite"),
    ("ClickHouse", "ClickHouse"),
]

if __name__ == "__main__":
    for owner, name in TARGET_REPOS:
        try:
            sync_repo(owner, name, max_pages=2)
        except Exception as e:
            print(f"[{owner}/{name}] Failed: {e}")
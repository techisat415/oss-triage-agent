import unittest
from unittest.mock import patch
from src.ingestion.manifests import NAMES, project_skills
from src.ingestion.profile_ingestor import ingest_github_profile
from src.ingestion.skills import select, identity, dimensions


class Profiles(unittest.TestCase):
    def test_manifests(self):
        samples = [
            '{"devDependencies":{"react":"18"}}',
            "fastapi>=1",
            '[project]\ndependencies=["psycopg[binary]"]',
            "require github.com/gin-gonic/gin v1.0",
            '[dependencies]\naxum="1"',
            "dependencies:\n  flutter:\n    sdk: flutter",
            "<dependency><artifactId>spring-boot-starter</artifactId></dependency>",
            'implementation "org.example:redis:1"',
        ]
        tech, domains = project_skills(
            {"manifests": dict(zip(NAMES, samples, strict=True))}, []
        )
        self.assertEqual(
            tech,
            [
                "React",
                "FastAPI",
                "PostgreSQL",
                "Gin",
                "Axum",
                "Flutter",
                "Spring",
                "Redis",
            ],
        )
        self.assertIn("Backend", domains)

    @patch("src.ingestion.skills.persist_profile", return_value=None)
    @patch("src.ingestion.profile_ingestor.Github")
    def test_nested_and_star(self, client, save):
        repo = dict(
            nameWithOwner="o/r",
            primaryLanguage={"name": "Python"},
            repositoryTopics={"nodes": []},
            root={"entries": [dict(name="backend", type="tree")]},
        )
        user = dict(
            repositories={"nodes": [repo]},
            starredRepositories={
                "nodes": [
                    dict(
                        isPrivate=False,
                        nameWithOwner="o/star",
                        primaryLanguage={"name": "Rust"},
                    )
                ]
            },
        )
        client.return_value.request.side_effect = [
            {"user": user},
            {"repository": {"m1": {"text": "django\nredis"}}},
        ]
        result = ingest_github_profile("o")
        self.assertEqual(result["skill_groups"]["frameworks"], ["Django"])
        self.assertNotIn("Rust", result["inferred_skills"])
        self.assertEqual(result["interests"], ["o/star"])
        self.assertEqual(client.return_value.request.call_count, 2)

    @patch("src.ingestion.skills.get_embedder")
    def test_semantic(self, model):
        vec = [1.0] + [0.0] * (dimensions() - 1)
        model.return_value.encode_query.return_value = vec
        items = [
            dict(model=key, domain=k, text=k, confidence=0.7, recent=None, vector=v)
            for key, k, v in [
                (identity(), "web", vec[::-1]),
                ("old", "wrong", vec),
                (identity(), "storage", vec),
            ]
        ]
        self.assertEqual(select(items, "persistence")[0]["domain"], "storage")

    @patch("src.ingestion.skills.persist_profile", return_value=None)
    @patch("src.ingestion.profile_ingestor.Github")
    def test_presentation(self, client, save):
        from fastapi.testclient import TestClient
        from src.api.main import app

        repo = dict(
            nameWithOwner="o/project",
            description="distributed queue",
            primaryLanguage={"name": "Python"},
            repositoryTopics={"nodes": []},
        )
        user = dict(
            bio="My bio",
            repositories={"nodes": [repo]},
            pullRequests={
                "nodes": [
                    dict(
                        repository=repo,
                        title="Fix a queue",
                        url="https://github.com/o/project/pull/1",
                        mergedAt="2025-01-01",
                    )
                ]
            },
        )
        client.return_value.request.return_value = {"user": user}
        client.return_value.errors = []
        response = TestClient(app).post(
            "/profile/github", json={"github_username": "o", "auto_sync_repos": False}
        )
        d = response.json()
        self.assertEqual(d["bio"], "My bio")
        self.assertIn("Fix a queue", d["preferences_summary"])
        self.assertEqual(d["projects"][0]["technologies"], ["Python"])
        self.assertEqual(d["contributions"][0]["repository"], "o/project")
        self.assertEqual(d["skill_groups"], save.call_args.args[2]["groups"])
        self.assertEqual(d["skill_groups"]["languages"], ["Python"])
        self.assertNotIn("manifests", repo)

    @patch("src.ingestion.skills.load_profile")
    def test_cached_profile(self, load):
        from src.ingestion.skills import profile

        load.return_value = [["React", "TypeScript"], [], None]
        self.assertEqual(profile("o", "React"), (["React", "TypeScript"], None))

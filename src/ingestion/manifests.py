"""Read dependency declarations as data. Never evaluate project configuration."""

import json
import re
import tomllib

NAMES = (
    "package.json",
    "requirements.txt",
    "pyproject.toml",
    "go.mod",
    "Cargo.toml",
    "pubspec.yaml",
    "pom.xml",
    "build.gradle",
)
FRAMEWORKS = "React Next.js Vue Angular Svelte Express NestJS Django Flask FastAPI Spring Flutter Rails Laravel Gin Actix Axum Tokio".split()
TECH = "PostgreSQL Redis MongoDB MySQL SQLite Elasticsearch Docker Kubernetes Kafka RabbitMQ GraphQL Prisma SQLAlchemy PyTorch NumPy Pandas pytest Vite Webpack Jest Tailwind TypeScript".split()
ALIASES = {x.lower(): x for x in FRAMEWORKS + TECH}
ALIASES.update(
    {
        "pg": "PostgreSQL",
        "postgres": "PostgreSQL",
        "psycopg": "PostgreSQL",
        "psycopg2": "PostgreSQL",
        "pymongo": "MongoDB",
        "mongoose": "MongoDB",
        "next": "Next.js",
        "@angular/core": "Angular",
        "@nestjs/core": "NestJS",
        "spring-boot": "Spring",
        "gin-gonic/gin": "Gin",
        "actix-web": "Actix",
        "torch": "PyTorch",
        "tailwindcss": "Tailwind",
        "ioredis": "Redis",
    }
)
DOMAINS = {
    "Backend": "fastapi django flask express spring gin axum backend grpc",
    "Web development": "react angular vue svelte next.js frontend",
    "Mobile": "flutter android ios dart",
    "Machine learning": "torch pytorch tensorflow transformers llm",
    "Data engineering": "pandas spark kafka airflow",
    "Databases": "postgresql mysql mongodb sqlite redis database",
    "Distributed systems": "distributed kafka rabbitmq grpc",
    "Infrastructure": "docker kubernetes terraform devops",
}


def dependencies(name, text):
    if not text or len(text) > 100000:
        return []
    try:
        if name == "package.json":
            data = json.loads(text)
            return [
                k
                for group in (
                    "dependencies",
                    "devDependencies",
                    "peerDependencies",
                    "optionalDependencies",
                )
                for k in data.get(group, {})
            ]
        if name in ("pyproject.toml", "Cargo.toml"):
            data = tomllib.loads(text)
            if name == "Cargo.toml":
                return [
                    k
                    for group in (data, data.get("workspace", {}))
                    for section in (
                        "dependencies",
                        "dev-dependencies",
                        "build-dependencies",
                    )
                    for k in group.get(section, {})
                ]
            project = data.get("project", {})
            poetry = data.get("tool", {}).get("poetry", {})
            items = [
                *project.get("dependencies", []),
                *poetry.get("dependencies", {}),
                *(
                    x
                    for group in project.get("optional-dependencies", {}).values()
                    for x in group
                ),
            ]
            return [
                m[0]
                for item in items
                if (m := re.match(r"[\w.-]+", item)) and m[0] != "python"
            ]
        if name == "requirements.txt":
            return re.findall(r"(?m)^[ \t]*([\w][\w.-]*)", text)
        if name == "go.mod":
            return re.findall(r"(?m)^[ \t]*(?:require\s+)?([\w./-]+)\s+v\d", text)
        if name == "pubspec.yaml":
            return [
                k
                for block in re.findall(
                    r"(?m)^(?:dev_)?dependencies:[ \t]*\n((?:[ \t]+.*\n?)*)", text
                )
                for k in re.findall(r"(?m)^  ([\w-]+):", block)
            ]
        if name == "pom.xml":
            return re.findall(
                r"<artifactId>\s*([\w.-]+)\s*</artifactId>",
                "\n".join(
                    re.findall(
                        r"<dependency>.*?</dependency>",
                        re.sub(r"<!--.*?-->", "", text, flags=re.S),
                        re.S,
                    )
                ),
            )
        if name == "build.gradle":
            return re.findall(
                r"""(?m)^\s*(?:implementation|api|testImplementation|runtimeOnly)\s*\(?\s*['"][^:'"]+:([\w.-]+)""",
                text,
            )
    except (ValueError, TypeError, AttributeError):
        pass
    return []


def normalize(raw):
    key = raw.lower()
    if key.startswith("spring-boot"):
        return "Spring"
    return ALIASES.get(key, ALIASES.get(key.split("/")[-1], raw))


def project_skills(repo, topics):
    deps = [
        normalize(d)
        for name, body in repo.get("manifests", {}).items()
        for d in dependencies(name.split("/")[-1], body)
        if isinstance(d, str)
    ]
    lang = (repo.get("primaryLanguage") or {}).get("name")
    tech = list(dict.fromkeys([*filter(None, [lang]), *deps, *map(normalize, topics)]))
    text = " ".join([repo.get("description") or "", *tech]).lower()
    words = set(re.findall(r"[\w.]+", text))
    domains = [k for k, v in DOMAINS.items() if words.intersection(v.split())]
    return tech, domains

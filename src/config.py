from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    github_token: str
    database_url: str = "postgresql://triage:triage_dev_password@localhost:5432/oss_triage"
    redis_url: str = "redis://localhost:6379/0"
    embedding_model: str = "BAAI/bge-base-en-v1.5"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
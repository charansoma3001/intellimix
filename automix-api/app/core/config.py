from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # API Settings
    app_name: str = "Automix API"
    app_version: str = "1.0.0"
    environment: str = "development"
    
    # Audio Processing
    sample_rate: int = 44100
    max_file_size_mb: int = 100
    
    # Celery/Redis
    redis_url: str = "redis://localhost:6379/0"
    
    # Database
    database_url: str = "postgresql://user:password@localhost:5432/automix"
    
    # S3 Storage
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    s3_bucket_name: str = "automix-storage"
    
    class Config:
        env_file = ".env"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    """Cached settings instance"""
    return Settings()

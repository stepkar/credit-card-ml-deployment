from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
  model_config = SettingsConfigDict(env_file=".env", env_ignore_empty=True, extra="ignore")

  models_dir: Path = Path(__file__).resolve().parent.parent / "models"
  data_path: Path = Path(__file__).resolve().parent.parent / "data" / "UCI_Credit_Card.csv"

  host: str = "0.0.0.0"
  port: int = 5001

  default_model_version: str = "v2"

settings = Settings()
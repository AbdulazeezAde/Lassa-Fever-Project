from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Auth
    SECRET_KEY: str = "dev-secret-change-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 480
    ADMIN_USERNAME: str = "admin"
    ADMIN_EMAIL: str = "admin@example.com"
    ADMIN_PASSWORD: str = "admin"

    # CSV data
    CSV_DATA_PATH: str = "./datasets/raw/lassa_fever_data.csv"
    AUTO_TRAIN_ON_STARTUP: bool = True
    AUTO_FORECAST_ON_STARTUP: bool = True

    # App
    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"
    BACKEND_PORT: int = 8000
    FRONTEND_PORT: int = 8501

    # Alert thresholds (confirmed cases / week, national)
    ALERT_THRESHOLD_LOW: float = 20.0
    ALERT_THRESHOLD_MEDIUM: float = 50.0
    ALERT_THRESHOLD_HIGH: float = 100.0
    ALERT_THRESHOLD_CRITICAL: float = 200.0


settings = Settings()



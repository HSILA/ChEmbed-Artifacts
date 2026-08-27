from pathlib import Path

from pydantic import BaseModel, Field, field_validator


MODULE_DIR = Path(__file__).resolve().parent


def module_path(value: str) -> str:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = MODULE_DIR / path
    return str(path.resolve())


class GatherConfig(BaseModel):
    jsonl_path: str = Field(
        "files/chemrxiv_metadata.jsonl",
        description="Path to append JSONL metadata lines",
    )
    csv_path: str = Field(
        "files/chemrxiv_metadata.csv",
        description="Path to write CSV with ChemRxiv metadata",
    )
    batch_size: int = Field(
        1000, description="Number of gathered items per batch before pausing"
    )
    batch_delay: int = Field(
        120, description="Pause in seconds after each batch completes"
    )
    cooldown_time: int = Field(
        120,
        description="Cooldown in seconds after connection errors before retrying loop",
    )
    request_delay: float = Field(
        1.0, description="Delay in seconds between requests to ChemRxiv API"
    )

    _resolve_paths = field_validator("jsonl_path", "csv_path")(module_path)


class DownloadConfig(BaseModel):
    jsonl_path: str = Field(
        "files/chemrxiv_metadata.jsonl",
        description="Path to JSONL file created in gather stage",
    )
    download_dir: str = Field(
        "files/papers",
        description="Directory to save downloaded PDF files",
    )
    batch_size: int = Field(
        1000, description="Number of successful downloads per batch before pausing"
    )
    batch_delay: int = Field(
        120, description="Pause in seconds after each batch completes"
    )
    cooldown_time: int = Field(
        120,
        description="Cooldown in seconds after connection errors before retrying loop",
    )
    request_delay: float = Field(
        1.0, description="Delay in seconds between consecutive downloads"
    )

    _resolve_paths = field_validator("jsonl_path", "download_dir")(module_path)


class ChemRxivConfig(BaseModel):
    gather: GatherConfig = Field(..., description="Gather stage configuration")
    download: DownloadConfig = Field(..., description="Download stage configuration")

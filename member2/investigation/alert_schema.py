from typing import Optional
from pydantic import BaseModel, Field


class SecurityAlert(BaseModel):
    """Common alert contract passed from dataset detection to investigation."""

    alert_id: str
    timestamp: Optional[str] = None
    source_ip: Optional[str] = None
    destination_ip: Optional[str] = None
    source_port: Optional[int] = None
    destination_port: Optional[int] = None
    protocol: Optional[str] = None
    attack_type: str
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    dataset: Optional[str] = None
    occurrence_count: int = Field(default=1, ge=1)
    average_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)

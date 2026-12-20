"""Database tables: projects, experiments (config/workflow snapshots), job records.

Large signal arrays are never stored here — run payloads live as JSON files under
platform_data/runs/, datasets in data/*.npz, checkpoints in models/.
"""
from __future__ import annotations

import datetime as _dt
import uuid

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base


def _uuid() -> str:
    """Generate a random 32-hex-digit identifier."""
    return uuid.uuid4().hex


def _now() -> _dt.datetime:
    """Current UTC time with timezone (for timestamp columns)."""
    return _dt.datetime.now(_dt.timezone.utc)


class Project(Base):
    """Laboratory project grouping experiments (single default project in v1)."""
    __tablename__ = "projects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200), default="NeuroWave Laboratory")
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)

    experiments: Mapped[list["Experiment"]] = relationship(back_populates="project")


class Experiment(Base):
    """Stored experiment: config/workflow snapshots, seed, status and result reference."""
    __tablename__ = "experiments"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), default=1)
    name: Mapped[str] = mapped_column(String(300))
    description: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(32), default="draft")
    config_json: Mapped[str] = mapped_column(Text)          # SimulationConfig snapshot (dict JSON)
    workflow_json: Mapped[str | None] = mapped_column(Text, nullable=True)  # React Flow graph JSON
    scenario_key: Mapped[str | None] = mapped_column(String(64), nullable=True)
    seed: Mapped[int] = mapped_column(Integer, default=0)
    software_version: Mapped[str] = mapped_column(String(64), default="")
    result_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)

    project: Mapped[Project] = relationship(back_populates="experiments")
    jobs: Mapped[list["JobRecord"]] = relationship(back_populates="experiment")


class JobRecord(Base):
    """Persisted background-job record mirroring the in-memory Job state."""
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    experiment_id: Mapped[str | None] = mapped_column(
        ForeignKey("experiments.id"), nullable=True, default=None)
    kind: Mapped[str] = mapped_column(String(32))            # simulation | sweep | training
    status: Mapped[str] = mapped_column(String(32), default="queued")
    progress_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)
    started_at: Mapped[_dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[_dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    experiment: Mapped[Experiment | None] = relationship(back_populates="jobs")

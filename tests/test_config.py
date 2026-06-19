"""Tests for centralized ProjectConfig."""

import os
from pathlib import Path

import pytest


def test_config_default_values():
    """Test that ProjectConfig loads with sensible defaults."""
    from src.config import ProjectConfig

    config = ProjectConfig()

    assert config.ollama_host == os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    assert config.temperature >= 0.0
    assert config.top_k > 0
    assert config.top_k_initial > 0
    assert config.top_k_final > 0
    assert config.rrf_k > 0
    assert config.num_rewrites >= 1


def test_config_paths_are_pathlib():
    """Test that all path fields are Path objects."""
    from src.config import ProjectConfig

    config = ProjectConfig()

    assert isinstance(config.project_root, Path)
    assert isinstance(config.corpus_dir, Path)
    assert isinstance(config.index_dir, Path)
    assert isinstance(config.results_dir, Path)
    assert isinstance(config.bm25_path, Path)
    assert isinstance(config.sqlite_path, Path)
    assert isinstance(config.chromadb_dir, Path)


def test_config_override():
    """Test that config fields can be overridden."""
    from src.config import ProjectConfig

    config = ProjectConfig(
        temperature=0.5,
        top_k=10,
        llm_model="test-model",
    )

    assert config.temperature == 0.5
    assert config.top_k == 10
    assert config.llm_model == "test-model"


def test_config_system_prompt_not_empty():
    """Test that the system prompt is set."""
    from src.config import ProjectConfig

    config = ProjectConfig()
    assert config.system_prompt
    assert len(config.system_prompt) > 20


def test_config_results_dir_created():
    """Test that results directory is created on init."""
    from src.config import ProjectConfig

    config = ProjectConfig()
    assert config.results_dir.exists()

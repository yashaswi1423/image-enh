"""Tests for API health and model info endpoints."""

import pytest


def test_health_check(client):
    """Test the health check endpoint."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "version" in data
    assert "device" in data
    assert "cuda_available" in data


def test_models_info(client):
    """Test the models info endpoint."""
    response = client.get("/api/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert "models" in data
    assert len(data["models"]) >= 3
    model_names = [m["name"] for m in data["models"]]
    assert "SwinIR" in model_names
    assert "U-Net" in model_names
    assert "Stable Diffusion" in model_names


def test_root_endpoint(client):
    """Test the root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "app" in data
    assert "version" in data


def test_history_list(client):
    """Test listing history records."""
    response = client.get("/api/v1/history")
    assert response.status_code == 200
    data = response.json()
    assert "items" in data
    assert "total" in data

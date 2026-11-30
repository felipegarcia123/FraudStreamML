from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_docker_image_is_locked_non_root_and_excludes_local_datasets() -> None:
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    dockerignore = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")

    assert "python:3.12.16-slim-bookworm" in dockerfile
    assert "uv sync --frozen --no-dev" in dockerfile
    assert "USER 10001:10001" in dockerfile
    assert '--workers", "1' in dockerfile
    assert "data" in dockerignore
    assert "artifacts" in dockerignore
    assert ".env" in dockerignore


def test_ml_compose_does_not_manage_postgres_or_its_volume() -> None:
    compose = (PROJECT_ROOT / "compose.ml.yaml").read_text(encoding="utf-8")

    assert "  api:" in compose
    assert "  pipeline:" in compose
    assert "  postgres:" not in compose
    assert "postgres_data" not in compose
    assert "external: true" in compose
    assert "fraudstreamml_default" in compose
    assert "fraudstreamml_integration_test" not in compose
    assert "${FRAUDSTREAM_TEST_DATABASE_URL:?" in compose
    assert 'FRAUDSTREAM_DOCKER_TEST_DATABASE: "1"' in compose


def test_env_example_neparates_integration_and_main_database_names() -> None:
    example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")

    assert (
        "DATABASE_URL=postgresql://fraudstream:local-only-change-me@127.0.0.1:54329/fraudstream\n"
        in example
    )
    assert (
        "FRAUDSTREAM_TEST_DATABASE_URL=postgresql://fraudstream:local-only-change-me@127.0.0.1:54329/fraudstreamml_integration_test"
        in example
    )

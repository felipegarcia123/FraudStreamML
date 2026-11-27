"""FastAPI application for local, non-blocking fraud risk scoring."""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from fraudstream_ml.serving import (
    FrozenModel,
    ServingSettings,
    load_verified_model,
    score_transaction,
    validate_transaction_amount,
    validate_transaction_type,
)

logger = logging.getLogger("fraudstream_ml.api")
TransactionType = Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]


class ScoreRequest(BaseModel):
    """Only the two serving-time inputs are accepted."""

    model_config = ConfigDict(extra="forbid", strict=True)

    type: TransactionType = Field(description="PaySim transaction type")
    amount: Annotated[
        float,
        Field(ge=0, allow_inf_nan=False, description="Non-negative finite transaction amount"),
    ]

    @field_validator("type", mode="before")
    @classmethod
    def type_must_be_supported(cls, value: object) -> str:
        return validate_transaction_type(value)

    @field_validator("amount", mode="before")
    @classmethod
    def amount_must_be_json_float(cls, value: object) -> float:
        return validate_transaction_amount(value)


class ScoreResponse(BaseModel):
    """Risk score response; the score is not a calibrated probability."""

    model_config = ConfigDict(extra="forbid", strict=True)

    risk_score: float = Field(allow_inf_nan=False)
    threshold: float = Field(allow_inf_nan=False)
    is_flagged: bool
    model_run_id: str
    calibrated_probability: Literal[False]


class ServiceStatus(BaseModel):
    status: Literal["alive", "ready"]


def create_app(
    *,
    settings: ServingSettings | None = None,
    model_loader: Callable[[ServingSettings], FrozenModel] | None = None,
) -> FastAPI:
    """Create an app; the verified model is loaded once in its lifespan."""
    trusted_settings = settings or ServingSettings.from_environment()
    loader = model_loader or load_verified_model

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.scorer = None
        app.state.load_failure_type = None
        try:
            app.state.scorer = loader(trusted_settings)
        except Exception as error:
            # Do not log exception text: integrity errors can contain local paths.
            app.state.load_failure_type = type(error).__name__
            logger.error("frozen model failed verification/load (%s)", type(error).__name__)
        yield
        app.state.scorer = None

    app = FastAPI(
        title="FraudStream ML Risk Scoring",
        version="1.0.0",
        description=(
            "Local inference using a verified, frozen HistGradientBoosting model. "
            "The endpoint returns a risk score and does not block transactions."
        ),
        lifespan=lifespan,
    )

    @app.exception_handler(RequestValidationError)
    async def invalid_request_handler(
        request: Request,
        error: RequestValidationError,
    ) -> JSONResponse:
        # Keep error responses generic and avoid echoing transaction values.
        del request, error
        return JSONResponse(status_code=422, content={"detail": "Invalid score request"})

    @app.get("/health", response_model=ServiceStatus, tags=["operations"])
    async def health() -> ServiceStatus:
        """Report that the local process is alive, independent of model readiness."""
        return ServiceStatus(status="alive")

    @app.get(
        "/ready",
        response_model=ServiceStatus,
        responses={503: {"description": "Verified model unavailable"}},
        tags=["operations"],
    )
    async def ready(request: Request) -> ServiceStatus:
        """Report readiness only after the pinned model passed integrity checks."""
        if request.app.state.scorer is None:
            raise HTTPException(status_code=503, detail="Verified model unavailable")
        return ServiceStatus(status="ready")

    @app.post(
        "/v1/score",
        response_model=ScoreResponse,
        responses={
            422: {"description": "Invalid request"},
            503: {"description": "Verified model unavailable"},
            500: {"description": "Inference failed"},
        },
        tags=["scoring"],
        summary="Score one transaction",
    )
    async def score(request: Request, body: ScoreRequest) -> ScoreResponse:
        """Return a frozen-model risk score without making a transaction decision."""
        scorer = request.app.state.scorer
        if scorer is None:
            raise HTTPException(status_code=503, detail="Verified model unavailable")
        try:
            result = score_transaction(body.type, body.amount, scorer)
        except Exception as error:
            # No request data, model paths, or exception text are logged or returned.
            logger.error("inference failed (%s)", type(error).__name__)
            raise HTTPException(status_code=500, detail="Scoring failed") from None
        return ScoreResponse(**asdict(result))

    return app


app = create_app()

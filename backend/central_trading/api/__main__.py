"""Run the API: ``python -m central_trading.api`` (dev server with reload)."""

import os

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "central_trading.api.app:app",
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8000")),
        reload=os.environ.get("ENVIRONMENT", "development") == "development",
    )

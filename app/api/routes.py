from fastapi import APIRouter
from .endpoints import verify_news

app_router = APIRouter()

# Route for /verify-news
app_router.post("/verify-news")(verify_news)
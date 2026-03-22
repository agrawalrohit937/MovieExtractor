import os
import json
import logging
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
from pydantic import BaseModel
from dotenv import load_dotenv

from sqlalchemy import create_engine, Column, Integer, String, Float, Text
from sqlalchemy.orm import sessionmaker, declarative_base

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_mistralai import ChatMistralAI

# ── Setup ─────────────────────────────────────────
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Movie Info Extractor", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

templates = Jinja2Templates(directory="templates")

# ── ENV VARIABLES ─────────────────────────────────
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
DATABASE_URL = os.getenv("DATABASE_URL")

if not MISTRAL_API_KEY:
    logger.warning("⚠️ MISTRAL_API_KEY not found")

if not DATABASE_URL:
    raise ValueError("❌ DATABASE_URL not found in .env")

# ── DATABASE SETUP ────────────────────────────────
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

class MovieDB(Base):
    __tablename__ = "movies"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String)
    release_year = Column(Integer)
    genre = Column(String)
    director = Column(String)
    cast = Column(Text)
    rating = Column(Float)
    summary = Column(Text)

Base.metadata.create_all(bind=engine)

# ── SCHEMA ───────────────────────────────────────
class Movie(BaseModel):
    title: str
    release_year: Optional[int] = None
    genre: List[str] = []
    director: Optional[str] = None
    cast: Optional[List[str]] = []
    rating: Optional[float] = None
    summary: str


class ExtractRequest(BaseModel):
    paragraph: str

# ── MODEL SETUP ──────────────────────────────────
def get_model():
    return ChatMistralAI(
        model="mistral-small-2506",
        temperature=0.1
    )

parser = PydanticOutputParser(pydantic_object=Movie)

prompt = ChatPromptTemplate.from_messages([
    ("system", """Extract movie information strictly as JSON.
Return ONLY JSON. No explanation.

{format_instructions}
"""),
    ("human", "{paragraph}")
])

# ── ROUTES ───────────────────────────────────────
@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/extract")
async def extract(body: ExtractRequest):
    paragraph = body.paragraph.strip()

    if not paragraph or len(paragraph) < 20:
        raise HTTPException(status_code=422, detail="Paragraph too short")

    try:
        model = get_model()

        final_prompt = prompt.invoke({
            "paragraph": paragraph,
            "format_instructions": parser.get_format_instructions()
        })

        response = model.invoke(final_prompt)
        raw_output = response.content

        logger.info(f"Raw output: {raw_output[:200]}...")

        # ── Parse JSON safely ──
        try:
            movie = parser.parse(raw_output)
        except:
            logger.warning("Parser failed, using fallback")
            start = raw_output.find("{")
            end = raw_output.rfind("}") + 1
            json_str = raw_output[start:end]
            data = json.loads(json_str)
            movie = Movie(**data)

        # ── SAVE TO DATABASE ──
        db = SessionLocal()

        db_movie = MovieDB(
            title=movie.title,
            release_year=movie.release_year,
            genre=",".join(movie.genre),
            director=movie.director,
            cast=",".join(movie.cast) if movie.cast else "",
            rating=movie.rating,
            summary=movie.summary
        )

        db.add(db_movie)
        db.commit()
        db.close()

        logger.info(f"✅ Saved: {movie.title}")

        return {
            "success": True,
            "data": movie.dict()
        }

    except Exception as e:
        logger.error(f"❌ Error: {str(e)}")
        return {
            "success": False,
            "error": "Extraction failed"
        }


@app.get("/movies")
async def get_movies():
    db = SessionLocal()
    movies = db.query(MovieDB).all()
    db.close()

    return [
        {
            "title": m.title,
            "year": m.release_year,
            "genre": m.genre,
            "rating": m.rating
        }
        for m in movies
    ]


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "version": "2.0"
    }
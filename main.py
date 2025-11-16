import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import requests

from database import db, create_document, get_documents
from schemas import Recipe

app = FastAPI(title="AI Recipe Ideas API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class IdeaRequest(BaseModel):
    ingredients: List[str] = []
    cuisine: Optional[str] = None
    dietary: Optional[str] = None
    servings: Optional[int] = None


class ImageRequest(BaseModel):
    prompt: str


def call_text_ai(prompt: str) -> str:
    """
    Simple AI text generation using OpenAI-compatible API if key exists.
    Falls back to a rule-based response if no key configured.
    """
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_COMPAT_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_COMPAT_BASE_URL") or "https://api.openai.com/v1"

    if api_key:
        try:
            # Use Chat Completions style request for broad compatibility
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                "messages": [
                    {"role": "system", "content": "You are a culinary expert who writes clear JSON."},
                    {"role": "user", "content": prompt},
                ],
                "response_format": {"type": "json_object"}
            }
            resp = requests.post(f"{base_url}/chat/completions", json=payload, headers=headers, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            return content
        except Exception as e:
            # Fallback to simple formatting
            pass

    # Fallback: return a minimal JSON-like structure as string
    return (
        '{"title":"Pantry Pasta","cuisine":"Italian","servings":2,'
        '"total_time":"25 min","ingredients":["pasta","olive oil","garlic","chili flakes"],'
        '"steps":["Boil pasta","Sauté garlic","Toss pasta with oil and chili"],'
        '"tips":["Reserve pasta water","Finish with lemon"],"nutrition":{"calories":"520"}}'
    )


def call_image_ai(prompt: str) -> Optional[str]:
    """Generate an image via an OpenAI-compatible images endpoint if configured."""
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_COMPAT_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_COMPAT_BASE_URL") or "https://api.openai.com/v1"
    if not api_key:
        return None
    try:
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {
            "model": os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-1"),
            "prompt": prompt,
            "size": "1024x1024",
        }
        resp = requests.post(f"{base_url}/images/generations", json=payload, headers=headers, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        # Support both base64 and URL outputs; prefer URL if present
        if "data" in data and len(data["data"]) > 0:
            item = data["data"][0]
            if "url" in item:
                return item["url"]
            if "b64_json" in item:
                return f"data:image/png;base64,{item['b64_json']}"
        return None
    except Exception:
        return None


@app.get("/")
def read_root():
    return {"message": "AI Recipe Ideas Backend"}


@app.get("/schema")
def get_schema():
    # Expose schemas for the database viewer
    from schemas import User, Product, Recipe as RecipeSchema
    return {
        "user": User.model_json_schema(),
        "product": Product.model_json_schema(),
        "recipe": RecipeSchema.model_json_schema(),
    }


@app.post("/api/ideas")
def generate_recipe_idea(req: IdeaRequest):
    """
    Uses an AI text model to produce a structured recipe JSON.
    Stores it in the database and returns it.
    """
    ingredients_str = ", ".join(req.ingredients) if req.ingredients else "pantry staples"
    prompt = (
        "Return a single JSON object for a compelling recipe that strictly follows this schema: "
        "{title:string,cuisine:string,servings:number,total_time:string,ingredients:string[],steps:string[],tips:string[],nutrition:object}. "
        f"Base it on these ingredients: {ingredients_str}. "
        f"Cuisine preference: {req.cuisine or 'any'}. Dietary: {req.dietary or 'none'}. Servings: {req.servings or 2}. "
        "Keep ingredients concise and steps clear."
    )
    content = call_text_ai(prompt)

    # Try to parse into Recipe
    try:
        import json
        data = json.loads(content)
        recipe = Recipe(**data)
    except Exception:
        # Minimal fallback
        recipe = Recipe(
            title="Chef's Surprise",
            cuisine=req.cuisine or "Fusion",
            servings=req.servings or 2,
            total_time="30 min",
            ingredients=req.ingredients or ["salt", "pepper"],
            steps=["Mix ingredients", "Cook until done"],
            tips=["Taste and adjust"],
            nutrition={"calories": "~400"},
        )

    # Generate an image for the recipe
    image_prompt = f"High-quality food photography of {recipe.title}, plated beautifully, natural lighting, 85mm lens, bokeh"
    image_url = call_image_ai(image_prompt)
    if image_url:
        recipe.image_url = image_url

    # Save to DB
    try:
        recipe_id = create_document("recipe", recipe)
    except Exception as e:
        # If DB not configured, continue without saving
        recipe_id = None

    out = recipe.model_dump()
    if recipe_id:
        out["id"] = recipe_id
    return out


@app.get("/api/recipes")
def list_recipes(limit: int = 20):
    try:
        docs = get_documents("recipe", limit=limit)
        # Convert ObjectId to string if present
        for d in docs:
            if "_id" in d:
                d["id"] = str(d.pop("_id"))
        return docs
    except Exception:
        # If DB not available, return empty list
        return []


@app.get("/test")
def test_database():
    response = {
        "backend": "✅ Running",
        "database": "❌ Not Available",
        "database_url": None,
        "database_name": None,
        "connection_status": "Not Connected",
        "collections": []
    }

    try:
        if db is not None:
            response["database"] = "✅ Available"
            response["database_url"] = "✅ Configured"
            response["database_name"] = db.name if hasattr(db, 'name') else "✅ Connected"
            response["connection_status"] = "Connected"
            try:
                collections = db.list_collection_names()
                response["collections"] = collections[:10]
                response["database"] = "✅ Connected & Working"
            except Exception as e:
                response["database"] = f"⚠️  Connected but Error: {str(e)[:50]}"
        else:
            response["database"] = "⚠️  Available but not initialized"
    except Exception as e:
        response["database"] = f"❌ Error: {str(e)[:50]}"

    import os as _os
    response["database_url"] = "✅ Set" if _os.getenv("DATABASE_URL") else "❌ Not Set"
    response["database_name"] = "✅ Set" if _os.getenv("DATABASE_NAME") else "❌ Not Set"

    return response


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)

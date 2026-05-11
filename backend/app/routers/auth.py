from fastapi import APIRouter, HTTPException, status

from ..config import get_settings
from ..models.user_repo import UserRepository
from ..schemas.auth import TokenResponse, UserLogin, UserPublic, UserRegister
from ..utils.security import create_access_token, hash_password, verify_password

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", response_model=UserPublic, status_code=status.HTTP_201_CREATED)
async def register(payload: UserRegister) -> UserPublic:
    repo = UserRepository()
    existing = await repo.get_by_email(payload.email)
    if existing:
        raise HTTPException(status.HTTP_409_CONFLICT, "Email already registered")
    doc = await repo.create(payload.email, hash_password(payload.password), payload.full_name)
    return UserPublic(id=str(doc["_id"]), email=doc["email"], full_name=doc.get("full_name"))


@router.post("/login", response_model=TokenResponse)
async def login(payload: UserLogin) -> TokenResponse:
    repo = UserRepository()
    user = await repo.get_by_email(payload.email)
    if not user or not verify_password(payload.password, user["hashed_password"]):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid credentials")
    token = create_access_token(str(user["_id"]), {"email": user["email"]})
    return TokenResponse(
        access_token=token,
        expires_in=get_settings().jwt_expires_minutes * 60,
    )

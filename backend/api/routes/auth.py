"""JWT authentication without a database dependency."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from jose import JWTError, jwt
from passlib.context import CryptContext
from pydantic import BaseModel

from backend.utils.config import settings

router = APIRouter()
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")


class UserCreate(BaseModel):
    username: str
    email: str
    password: str
    role: str = "viewer"


class Token(BaseModel):
    access_token: str
    token_type: str


@dataclass
class User:
    username: str
    email: str
    hashed_password: str
    role: str = "viewer"
    is_active: bool = True


USERS: dict[str, User] = {}


def _hash(password: str) -> str:
    return pwd_context.hash(password)


def _verify(plain: str, hashed: str) -> bool:
    return pwd_context.verify(plain, hashed)


def _create_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    to_encode = data.copy()
    expire = datetime.utcnow() + (expires_delta or timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES))
    to_encode["exp"] = expire
    return jwt.encode(to_encode, settings.SECRET_KEY, algorithm=settings.ALGORITHM)


def _ensure_admin_user() -> None:
    if settings.ADMIN_USERNAME not in USERS:
        USERS[settings.ADMIN_USERNAME] = User(
            username=settings.ADMIN_USERNAME,
            email=settings.ADMIN_EMAIL,
            hashed_password=_hash(settings.ADMIN_PASSWORD),
            role="admin",
        )


def get_current_user(token: str = Depends(oauth2_scheme)) -> User:
    credentials_exc = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise credentials_exc
    except JWTError:
        raise credentials_exc
    _ensure_admin_user()
    user = USERS.get(username)
    if user is None or not user.is_active:
        raise credentials_exc
    return user


@router.post("/register", status_code=201)
def register(user_in: UserCreate):
    _ensure_admin_user()
    if user_in.username in USERS:
        raise HTTPException(400, "Username already exists")
    user = User(
        username=user_in.username,
        email=user_in.email,
        hashed_password=_hash(user_in.password),
        role=user_in.role,
    )
    USERS[user.username] = user
    return {"username": user.username, "role": user.role}


@router.post("/token", response_model=Token)
def login(form_data: OAuth2PasswordRequestForm = Depends()):
    _ensure_admin_user()
    user = USERS.get(form_data.username)
    if not user or not _verify(form_data.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Incorrect username or password")
    token = _create_token({"sub": user.username, "role": user.role})
    return {"access_token": token, "token_type": "bearer"}


@router.get("/me")
def me(current_user: User = Depends(get_current_user)):
    return {"username": current_user.username, "email": current_user.email, "role": current_user.role}

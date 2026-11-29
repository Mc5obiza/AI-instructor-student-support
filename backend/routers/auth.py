from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, EmailStr, Field

try:
	from backend.helper import (
		_clear_logout_cookies,
		_create_access_token,
		_register_user_or_raise,
		_verify_login_or_raise,
	)
except ImportError:
	from helper import (
		_clear_logout_cookies,
		_create_access_token,
		_register_user_or_raise,
		_verify_login_or_raise,
	)


class RegisterRequest(BaseModel):
	username: str = Field(..., min_length=2)
	email: EmailStr
	password: str = Field(..., min_length=8)


router = APIRouter()


@router.post("/auth/register", status_code=201)
async def register(request: RegisterRequest) -> dict[str, str]:
	username = request.username.strip()
	email = str(request.email).strip().lower()
	if not username:
		raise HTTPException(status_code=400, detail="username is required")

	user_id = _register_user_or_raise(username=username, email=email, password=request.password)
	token = _create_access_token(user_id=user_id, email=email)
	return {"message": "Account created", "user_id": user_id, "token": token}


@router.post("/auth/login")
async def login(
	form_data: OAuth2PasswordRequestForm = Depends(),
) -> dict[str, str]:
	email = form_data.username.strip().lower()
	password = form_data.password
	if not email or not password:
		raise HTTPException(status_code=400, detail="email and password are required")

	user_id = _verify_login_or_raise(email=email, password=password)
	token = _create_access_token(user_id=user_id, email=email)
	return {"message": "Login successful", "token": token}


@router.post("/auth/logout")
async def logout(response: Response) -> dict[str, str]:
	_clear_logout_cookies(response)
	return {"message": "Successfully logged out"}


@router.get("/logout")
async def logout_simple(response: Response) -> dict[str, str]:
	_clear_logout_cookies(response)
	return {"message": "Successfully logged out"}

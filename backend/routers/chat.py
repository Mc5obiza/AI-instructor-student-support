from __future__ import annotations

import json
from typing import Any, AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from infrastructure.langfuse_client import get_langfuse_handler

try:
	from backend.helper import (
		CHAT_SESSION_COOKIE_NAME,
		CurrentUser,
		_clear_chat_session_cookie,
		_create_session_or_raise,
		_delete_session_or_raise,
		_get_messages_or_raise,
		_get_session_message_count,
		_get_sessions_or_raise,
		_resolve_or_create_session_id,
		_set_chat_session_cookie,
		_set_session_title_after_response,
		_store_message_or_raise,
		get_current_user,
	)
	from backend.observability.metrics import llm_chunk_text, observe_llm_time_to_first_token
	from backend.rag.memory import save_memory_turn
	from backend.rag.orchestrator import compile_prompt_with_orchestrator
	from backend.rag.rag_agent import build_generation_chain
except ImportError:
	from helper import (
		CHAT_SESSION_COOKIE_NAME,
		CurrentUser,
		_clear_chat_session_cookie,
		_create_session_or_raise,
		_delete_session_or_raise,
		_get_messages_or_raise,
		_get_session_message_count,
		_get_sessions_or_raise,
		_resolve_or_create_session_id,
		_set_chat_session_cookie,
		_set_session_title_after_response,
		_store_message_or_raise,
		get_current_user,
	)
	from observability.metrics import llm_chunk_text, observe_llm_time_to_first_token
	from rag.memory import save_memory_turn
	from rag.orchestrator import compile_prompt_with_orchestrator
	from rag.rag_agent import build_generation_chain


class PromptRequest(BaseModel):
	"""Request model for frontend prompt streaming."""
	prompt: str = Field(..., min_length=1)
	session_id: str | None = Field(default=None, min_length=1)
	user_id: str | None = Field(default=None, min_length=1)


router = APIRouter()


@router.post("/chat/session/new")
async def create_new_chat_session(
	response: Response,
	current_user: CurrentUser = Depends(get_current_user),
) -> dict[str, str]:
	session_id = _create_session_or_raise(user_id=current_user.user_id)
	_set_chat_session_cookie(response=response, session_id=session_id)
	return {"message": "New session created", "session_id": session_id}


@router.get("/chat/sessions")
async def list_chat_sessions(
	current_user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
	sessions = _get_sessions_or_raise(user_id=current_user.user_id)
	return {"sessions": sessions}


@router.delete("/chat/session/{session_id}")
async def delete_chat_session(
	session_id: str,
	request: Request,
	response: Response,
	current_user: CurrentUser = Depends(get_current_user),
) -> dict[str, str]:
	sessions = _get_sessions_or_raise(user_id=current_user.user_id)
	allowed_session_ids = {str(item.get("session_id", "")).strip() for item in sessions}
	if session_id not in allowed_session_ids:
		raise HTTPException(status_code=404, detail="Session not found")

	_delete_session_or_raise(session_id=session_id)
	if request.cookies.get(CHAT_SESSION_COOKIE_NAME) == session_id:
		_clear_chat_session_cookie(response)
	return {"message": "Session deleted", "session_id": session_id}


@router.get("/chat/session/{session_id}/messages")
async def get_chat_session_messages(
	session_id: str,
	current_user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
	sessions = _get_sessions_or_raise(user_id=current_user.user_id)
	allowed_session_ids = {str(item.get("session_id", "")).strip() for item in sessions}
	if session_id not in allowed_session_ids:
		raise HTTPException(status_code=404, detail="Session not found")

	messages = _get_messages_or_raise(session_id=session_id)
	return {"session_id": session_id, "messages": messages}


@router.post("/ask/stream")
async def ask_prompt_stream(
	request: PromptRequest,
	http_request: Request,
	current_user: CurrentUser = Depends(get_current_user),
) -> StreamingResponse:
	"""Stream SSE events with token chunks and final status."""
	prompt = request.prompt.strip()
	if not prompt:
		raise HTTPException(status_code=400, detail="prompt is required")

	session_id = _resolve_or_create_session_id(
		prompt=prompt,
		request_session_id=request.session_id,
		cookie_session_id=http_request.cookies.get(CHAT_SESSION_COOKIE_NAME),
		user_id=current_user.user_id,
	)
	message_count_before_user_message = _get_session_message_count(session_id=session_id)
	_store_message_or_raise(session_id=session_id, content=prompt, role="user")

	async def event_generator() -> AsyncIterator[str]:
		assistant_response = ""
		final_title: str | None = None
		try:
			compiled = compile_prompt_with_orchestrator(
				question=prompt,
				session_id=session_id,
			)
			conversation_memory = None

			if compiled.get("status") != "ok":
				token = str(compiled.get("message", "I do not have enough information."))
				assistant_response = token
				event = {"type": "token", "token": token}
				yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
			elif compiled.get("route") == "code_reviewer":
				token = str(compiled.get("answer", ""))
				assistant_response = token
				event = {"type": "token", "token": token}
				yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
			else:
				chat_llm = compiled.get("chat_llm")
				if chat_llm is None:
					token = "I do not have enough information to answer right now."
					assistant_response = token
					event = {"type": "token", "token": token}
					yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
				else:
					conversation_memory = compiled.get("conversation_memory")
					generation_chain = build_generation_chain(chat_llm)
					chain_input = {
						"memory_summary": compiled["memory_summary"],
						"question": prompt,
						"context": compiled["context"],
					}
					async for chunk in observe_llm_time_to_first_token(
						generation_chain.astream(
							chain_input,
							config={"callbacks": [get_langfuse_handler()]},
						),
					):
						token = llm_chunk_text(chunk)
						assistant_response += token
						event = {"type": "token", "token": token}
						yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

					if conversation_memory is not None:
						save_memory_turn(
							conversation_memory=conversation_memory,
							question=prompt,
							answer=assistant_response,
							session_id=session_id,
						)
			_store_message_or_raise(
				session_id=session_id,
				content=assistant_response,
				role="assistant",
			)
			final_title = _set_session_title_after_response(
				session_id=session_id,
				user_id=current_user.user_id,
				question=prompt,
				answer=assistant_response,
				message_count_before_user_message=message_count_before_user_message,
			)
			done_event: dict[str, Any] = {"type": "done"}
			if final_title:
				done_event["session_title"] = final_title
			yield f"data: {json.dumps(done_event, ensure_ascii=False)}\n\n"
		except Exception as exc:
			error_event = {"type": "error", "error": f"Failed to process prompt: {exc}"}
			yield f"data: {json.dumps(error_event, ensure_ascii=False)}\n\n"

	response = StreamingResponse(
		event_generator(),
		media_type="text/event-stream",
		headers={
			"Cache-Control": "no-cache",
			"Connection": "keep-alive",
			"X-Accel-Buffering": "no",
		},
	)
	_set_chat_session_cookie(response=response, session_id=session_id)
	return response

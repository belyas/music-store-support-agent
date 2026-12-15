"""Request dependencies shared by the customer and staff routes: sessions, thread keys, rate limits."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, Request, Response

from music_support.agent.context import SupportContext
from music_support.redis_ops import rate_limit, sessions

SESSION_COOKIE = "session"


@dataclass(frozen=True)
class Session:
    token: str
    context: SupportContext

    @property
    def owner(self) -> str:
        """Stable id of whoever owns this session's chat threads."""
        if self.context.user_id is not None:
            return f"{self.context.role}:{self.context.user_id}"
        # Guests are identified by their session. Hash the token so the secret
        # itself never ends up in thread ids stored in Postgres.
        return "guest:" + hashlib.sha256(self.token.encode()).hexdigest()[:16]


def set_session_cookie(request: Request, response: Response, token: str) -> None:
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=sessions.SESSION_TTL_SECONDS,
        httponly=True,  # page JavaScript cannot read it, so XSS cannot steal it
        samesite="lax",  # not sent on cross-site POSTs, which blocks CSRF on the API
        secure=request.url.scheme == "https",
    )


async def current_session(request: Request, response: Response) -> Session:
    """The caller's session; a fresh guest session if they have none (or it expired)."""
    redis = request.app.state.redis
    token = request.cookies.get(SESSION_COOKIE)
    context = await sessions.get_session(redis, token)
    if context is None:
        context = SupportContext()
        token = await sessions.create_session(redis, context)
    # Re-send the cookie on every request: Redis slides the session's expiry on each
    # use, and the cookie's Max-Age has to slide with it, or an active user's
    # browser would drop the cookie while the session is still valid.
    set_session_cookie(request, response, token)
    return Session(token=token, context=context)


SessionDep = Annotated[Session, Depends(current_session)]


def thread_key(session: Session, thread_id: str) -> str:
    # The checkpoint key combines the session owner with the client's thread id,
    # so one user can never load or continue another user's conversation, even
    # with a guessed or stolen thread id.
    return f"{session.owner}:{thread_id}"


async def enforce_rate_limit(request: Request, key: str, limit: int) -> None:
    try:
        await rate_limit.hit(request.app.state.redis, key, limit)
    except rate_limit.RateLimitExceeded as exc:
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please wait a moment.",
            headers={"Retry-After": str(exc.retry_after)},
        ) from exc


async def require_rep(session: SessionDep) -> Session:
    """Staff-only routes: approving refunds must never be reachable by customers."""
    if session.context.role != "rep":
        raise HTTPException(status_code=403, detail="Support staff only.")
    return session


RepDep = Annotated[Session, Depends(require_rep)]


async def require_rep_quietly(request: Request) -> Session:
    """Like require_rep, but reading the session doesn't extend it: for requests the
    page makes on a timer, so an open console alone can't keep a rep signed in."""
    token = request.cookies.get(SESSION_COOKIE)
    context = await sessions.peek_session(request.app.state.redis, token)
    if context is None or context.role != "rep":
        raise HTTPException(status_code=403, detail="Support staff only.")
    return Session(token=token, context=context)


QuietRepDep = Annotated[Session, Depends(require_rep_quietly)]

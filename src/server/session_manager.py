# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Author: Dave Wang

"""
Session Manager for Conversation History

Manages conversation sessions with:
- Thread-safe conversation history storage per session ID
- LRU eviction for memory management
- Automatic cleanup of stale sessions
- Per-session locking for concurrent access

Note: KV cache is managed internally by Transformers' generation utilities, not by this class.
This class only tracks conversation history for prompt construction.
"""

import asyncio
import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Union

logger = logging.getLogger(__name__)


@dataclass
class SessionState:
    """State for a conversation session."""

    session_id: str
    messages: list[dict[str, Any]] = field(
        default_factory=list
    )  # Conversation history as a list of messages
    last_access: float = field(default_factory=time.time)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class SessionManager:
    """
    Thread-safe session manager for conversation history.

    Features:
    - LRU eviction based on max_sessions limit
    - Per-session locking for concurrent requests
    - Automatic cleanup of stale sessions

    Note: KV cache is managed by Transformers' generation backend,
    not by this class. This only tracks conversation history text.
    """

    def __init__(
        self,
        max_sessions: int = 100,
        session_timeout_seconds: float = 3600.0,  # 1 hour
    ):
        """
        Initialize the session manager.

        Args:
            max_sessions: Maximum number of sessions to maintain
            session_timeout_seconds: Timeout for inactive sessions
        """
        self.max_sessions = max_sessions
        self.session_timeout_seconds = session_timeout_seconds

        # OrderedDict for LRU tracking
        self._sessions: OrderedDict[str, SessionState] = OrderedDict()
        self._global_lock = threading.Lock()

        logger.info(
            f"SessionManager initialized: max_sessions={max_sessions}, "
            f"timeout={session_timeout_seconds}s"
        )

    def get_or_create_session(self, session_id: str) -> SessionState:
        """
        Get existing session or create new one.

        Args:
            session_id: Unique identifier for the session

        Returns:
            SessionState object for the session
        """
        with self._global_lock:
            # Check if session exists
            if session_id in self._sessions:
                # Move to end (most recently used)
                self._sessions.move_to_end(session_id)
                session = self._sessions[session_id]
                session.last_access = time.time()
                logger.debug(f"Retrieved existing session: {session_id}")
                return session

            # Create new session
            session = SessionState(
                session_id=session_id,
            )

            # Evict oldest session if at capacity
            if len(self._sessions) >= self.max_sessions:
                oldest_id, oldest_session = self._sessions.popitem(last=False)
                logger.info(
                    f"LRU eviction: removing session {oldest_id} to make room for {session_id}"
                )
                self._cleanup_session_state(oldest_session)

            self._sessions[session_id] = session
            logger.info(
                f"Created new session: {session_id} (total sessions: {len(self._sessions)})"
            )
            return session

    def add_message(self, session_id: str, role: str, content: Union[str, list[dict[str, Any]]]):
        """
        Add a message to the session history.

        Args:
            session_id: Session identifier
            role: Message role (user, assistant, system)
            content: Message content (text or list of multi-modal parts)
        """
        with self._global_lock:
            if session_id in self._sessions:
                session = self._sessions[session_id]
                session.messages.append({"role": role, "content": content})
                session.last_access = time.time()
                self._sessions.move_to_end(session_id)
                logger.debug(
                    f"Added {role} message to session {session_id} "
                    f"(history length: {len(session.messages)} messages)"
                )
            else:
                logger.warning(f"Attempted to add message to non-existent session: {session_id}")

    def delete_session(self, session_id: str):
        """
        Explicitly delete a session and free resources.

        Args:
            session_id: Session identifier to delete
        """
        with self._global_lock:
            if session_id in self._sessions:
                session = self._sessions.pop(session_id)
                self._cleanup_session_state(session)
                logger.info(f"Deleted session: {session_id} (remaining: {len(self._sessions)})")
            else:
                logger.debug(f"Delete requested for non-existent session: {session_id}")

    def cleanup_stale_sessions(self):
        """
        Remove sessions that haven't been accessed recently.

        This method should be called periodically to prevent memory leaks.
        """
        with self._global_lock:
            now = time.time()
            stale_sessions = [
                sid
                for sid, session in self._sessions.items()
                if now - session.last_access > self.session_timeout_seconds
            ]

            if stale_sessions:
                logger.info(f"Cleaning up {len(stale_sessions)} stale session(s)")

            for sid in stale_sessions:
                session = self._sessions.pop(sid)
                self._cleanup_session_state(session)
                logger.debug(
                    f"Removed stale session: {sid} (inactive for {now - session.last_access:.1f}s)"
                )

    def _cleanup_session_state(self, session: SessionState):
        """
        Cleanup session resources.

        Args:
            session: SessionState to clean up
        """
        # Previously handled GPU memory cleanup, but Transformers now manages KV cache.
        # Keeping this hook for future cleanup needs.
        logger.debug(f"cleaned up session: {session.session_id}")

    def get_stats(self) -> dict[str, Any]:
        """
        Get session manager statistics.

        Returns:
            Dictionary containing statistics about active sessions
        """
        with self._global_lock:
            return {
                "active_sessions": len(self._sessions),
                "max_sessions": self.max_sessions,
                "session_ids": list(self._sessions.keys()),
                "timeout_seconds": self.session_timeout_seconds,
            }

    def __repr__(self) -> str:
        """String representation of SessionManager."""
        stats = self.get_stats()
        return (
            f"SessionManager(active={stats['active_sessions']}, "
            f"max={stats['max_sessions']}, "
            f"timeout={stats['timeout_seconds']}s)"
        )

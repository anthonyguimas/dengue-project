"""Histórico das conversas salvo em SQLite e trimmer que limita o que vai para o modelo."""

import json
import sqlite3
from pathlib import Path

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, message_to_dict, messages_from_dict, trim_messages
from langchain_core.runnables import Runnable

from src.common.paths import HISTORY_DB_PATH

MAX_MESSAGES = 10


class SQLiteChatHistory(BaseChatMessageHistory):
    """Histórico de mensagens persistido em SQLite, separado por session_id.

    Usa só o sqlite3 da biblioteca padrão, então funciona tanto no terminal quanto na API
    (as versões assíncronas do BaseChatMessageHistory rodam estes métodos em uma thread).
    """

    def __init__(self, session_id: str, db_path: Path = HISTORY_DB_PATH):
        self.session_id = session_id
        self.db_path = db_path
        with self._connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS messages ("
                " id INTEGER PRIMARY KEY AUTOINCREMENT,"
                " session_id TEXT NOT NULL,"
                " message TEXT NOT NULL)"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    @property
    def messages(self) -> list[BaseMessage]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT message FROM messages WHERE session_id = ? ORDER BY id",
                (self.session_id,),
            ).fetchall()
        return messages_from_dict([json.loads(row[0]) for row in rows])

    def add_messages(self, messages: list[BaseMessage]) -> None:
        with self._connect() as conn:
            conn.executemany(
                "INSERT INTO messages (session_id, message) VALUES (?, ?)",
                [(self.session_id, json.dumps(message_to_dict(m), ensure_ascii=False)) for m in messages],
            )

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (self.session_id,))


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    return SQLiteChatHistory(session_id)


def build_trimmer(max_messages: int = MAX_MESSAGES) -> Runnable:
    """Mantém só as últimas mensagens; o histórico completo continua salvo no banco."""
    return trim_messages(strategy="last", max_tokens=max_messages, token_counter=len, start_on="human")

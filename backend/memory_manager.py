
import sqlite3
import os
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATABASE_DIR = os.path.join(BASE_DIR, "database")
DATABASE_PATH = os.path.join(DATABASE_DIR, "chat_history.db")


def get_connection():
    os.makedirs(DATABASE_DIR, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database():
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS customers (
            customer_id TEXT PRIMARY KEY,
            customer_name TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)

    columns = [
        row[1]
        for row in cursor.execute(
            "PRAGMA table_info(conversations)"
        ).fetchall()
    ]

    if "customer_id" not in columns:
        cursor.execute("""
            ALTER TABLE conversations
            ADD COLUMN customer_id TEXT REFERENCES customers(customer_id)
        """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id INTEGER NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (conversation_id)
                REFERENCES conversations(id)
                ON DELETE CASCADE
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS customer_memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id TEXT NOT NULL,
            memory_key TEXT NOT NULL,
            memory_value TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (customer_id)
                REFERENCES customers(customer_id)
                ON DELETE CASCADE,
            UNIQUE(customer_id, memory_key)
        )
    """)

    connection.commit()
    connection.close()


# CUSTOMER MANAGEMENT

def create_customer(customer_id, customer_name):
    connection = get_connection()
    current_time = datetime.now().isoformat()

    connection.execute("""
        INSERT OR IGNORE INTO customers (
            customer_id, customer_name, created_at
        )
        VALUES (?, ?, ?)
    """, (customer_id, customer_name, current_time))

    connection.commit()
    connection.close()


def get_customers():
    connection = get_connection()

    cursor = connection.cursor()
    cursor.execute("""
        SELECT customer_id, customer_name
        FROM customers
        ORDER BY customer_name
    """)

    customers = cursor.fetchall()
    connection.close()
    return customers


# CONVERSATION MANAGEMENT

def create_conversation(title="New Chat", customer_id=None):
    connection = get_connection()
    current_time = datetime.now().isoformat()

    cursor = connection.cursor()
    cursor.execute("""
        INSERT INTO conversations (
            title, created_at, updated_at, customer_id
        )
        VALUES (?, ?, ?, ?)
    """, (title, current_time, current_time, customer_id))

    conversation_id = cursor.lastrowid

    connection.commit()
    connection.close()
    return conversation_id


def save_message(conversation_id, role, content):
    connection = get_connection()
    current_time = datetime.now().isoformat()

    cursor = connection.cursor()
    cursor.execute("""
        INSERT INTO messages (
            conversation_id, role, content, created_at
        )
        VALUES (?, ?, ?, ?)
    """, (conversation_id, role, content, current_time))

    cursor.execute("""
        UPDATE conversations
        SET updated_at = ?
        WHERE id = ?
    """, (current_time, conversation_id))

    connection.commit()
    connection.close()


def get_conversations(customer_id=None):
    """Retrieve conversations for a specific customer or legacy chats."""

    connection = get_connection()
    cursor = connection.cursor()

    if customer_id is None:
        # SQLite requires IS NULL, not = NULL
        cursor.execute("""
            SELECT id, title, created_at, updated_at
            FROM conversations
            WHERE customer_id IS NULL
            ORDER BY updated_at DESC
        """)
    else:
        cursor.execute("""
            SELECT id, title, created_at, updated_at
            FROM conversations
            WHERE customer_id = ?
            ORDER BY updated_at DESC
        """, (customer_id,))

    conversations = cursor.fetchall()
    connection.close()
    return conversations


def get_messages(conversation_id):
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        SELECT role, content, created_at
        FROM messages
        WHERE conversation_id = ?
        ORDER BY id ASC
    """, (conversation_id,))

    messages = cursor.fetchall()
    connection.close()
    return messages


def delete_conversation(conversation_id):
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        DELETE FROM conversations
        WHERE id = ?
    """, (conversation_id,))

    deleted = cursor.rowcount
    connection.commit()
    connection.close()
    return deleted


# CUSTOMER MEMORY

def save_memory(customer_id, memory_key, memory_value):
    connection = get_connection()
    current_time = datetime.now().isoformat()

    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO customer_memories (
            customer_id, memory_key, memory_value,
            created_at, updated_at
        )
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(customer_id, memory_key)
        DO UPDATE SET
            memory_value = excluded.memory_value,
            updated_at = excluded.updated_at
    """, (
        customer_id,
        memory_key,
        memory_value,
        current_time,
        current_time
    ))

    connection.commit()
    connection.close()


def get_customer_memories(customer_id):
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        SELECT memory_key, memory_value
        FROM customer_memories
        WHERE customer_id = ?
        ORDER BY updated_at DESC
    """, (customer_id,))

    memories = cursor.fetchall()
    connection.close()
    return memories


def delete_memory(customer_id, memory_key):
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        DELETE FROM customer_memories
        WHERE customer_id = ? AND memory_key = ?
    """, (customer_id, memory_key))

    deleted = cursor.rowcount
    connection.commit()
    connection.close()
    return deleted


def delete_all_customer_memories(customer_id):
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        DELETE FROM customer_memories
        WHERE customer_id = ?
    """, (customer_id,))

    deleted = cursor.rowcount
    connection.commit()
    connection.close()
    return deleted

"""Database layer: SQLite by default, MySQL when DATABASE_URL=mysql://user:pass@host:3306/dbname"""
import sqlite3
from urllib.parse import unquote, urlparse

try:
    import pymysql
    import pymysql.cursors
except ImportError:          # MySQL is optional
    pymysql = None

INTEGRITY_ERRORS = (sqlite3.IntegrityError,) + ((pymysql.IntegrityError,) if pymysql else ())


class Row(dict):
    """dict row that also supports row[0], so queries behave the same on SQLite and MySQL."""
    def __getitem__(self, key):
        if isinstance(key, int):
            return list(self.values())[key]
        return super().__getitem__(key)


if pymysql:
    class RowCursor(pymysql.cursors.DictCursor):
        dict_type = Row


class Connection:
    def __init__(self, raw, mysql):
        self.raw, self.mysql = raw, mysql

    def execute(self, sql, params=()):
        if self.mysql:                                   # code uses ? placeholders everywhere
            cur = self.raw.cursor()
            cur.execute(sql.replace("?", "%s"), tuple(params))
            return cur
        return self.raw.execute(sql, params)

    def commit(self):
        self.raw.commit()

    def close(self):
        self.raw.close()


def connect(url: str, sqlite_path: str) -> Connection:
    if url.startswith(("mysql://", "mysql+pymysql://")):
        if pymysql is None:
            raise RuntimeError("MySQL selected but PyMySQL is missing: pip install PyMySQL cryptography")
        u = urlparse(url.replace("mysql+pymysql://", "mysql://"))
        raw = pymysql.connect(host=u.hostname or "localhost", port=u.port or 3306,
                              user=unquote(u.username or ""), password=unquote(u.password or ""),
                              database=u.path.lstrip("/"), charset="utf8mb4", cursorclass=RowCursor)
        return Connection(raw, True)
    raw = sqlite3.connect(sqlite_path)
    raw.row_factory = sqlite3.Row
    return Connection(raw, False)


def init_schema(conn: Connection) -> None:
    my = conn.mysql
    pk = "INT AUTO_INCREMENT PRIMARY KEY" if my else "INTEGER PRIMARY KEY AUTOINCREMENT"
    s = (lambda n: f"VARCHAR({n})") if my else (lambda n: "TEXT")
    big = "LONGTEXT" if my else "TEXT"
    conn.execute(f"""CREATE TABLE IF NOT EXISTS users(
        id {pk}, email {s(255)} UNIQUE NOT NULL, password_hash {s(255)} NOT NULL,
        is_admin INTEGER NOT NULL DEFAULT 0, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
    conn.execute(f"""CREATE TABLE IF NOT EXISTS events(
        id {pk}, user_id INTEGER, email {s(255)}, kind {s(20)}, summary {s(255)},
        verdict {s(60)}, score INTEGER, result_json {big}, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
    conn.execute(f"""CREATE TABLE IF NOT EXISTS image_hashes(
        id {pk}, hash {s(32)}, filename {s(255)}, user_id INTEGER, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
    if not my:                                           # upgrade databases created by older versions
        for table, col, ddl in (("users", "is_admin", "INTEGER NOT NULL DEFAULT 0"), ("events", "result_json", "TEXT")):
            if col not in [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")
    conn.commit()

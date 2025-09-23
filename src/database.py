import sqlite3

def init_db():
    conn = sqlite3.connect("captures.db")
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS captures (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            stream_id TEXT,
            track_id INTEGER,
            roi_name TEXT,
            confidence REAL,
            duration INTEGER,
            image_path TEXT,
            timestamp TEXT,
            x1 INTEGER,
            y1 INTEGER,
            x2 INTEGER,
            y2 INTEGER
        )
    ''')
    conn.commit()
    conn.close()

# Call once at startup
init_db()

def store_capture_data(stream_id, track_id, roi_name, confidence, duration, image_path, timestamp, x1, y1, x2, y2):
    conn = sqlite3.connect("captures.db")
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO captures (stream_id, track_id, roi_name, confidence, duration, image_path, timestamp, x1, y1, x2, y2)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (stream_id, track_id, roi_name, confidence, duration, image_path, timestamp, x1, y1, x2, y2))
    conn.commit()
    conn.close()


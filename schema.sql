-- Store student information
CREATE TABLE IF NOT EXISTS student (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL UNIQUE,
  reg_no TEXT,
  class TEXT,
  section TEXT,
  -- We will store the 128-d face encoding as a blob
  -- Storing as FLOAT64 blob
  face_encoding BLOB NOT NULL
);

-- Store a log of every attendance mark
CREATE TABLE IF NOT EXISTS attendance_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  student_id INTEGER NOT NULL,
  timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (student_id) REFERENCES student (id)
);

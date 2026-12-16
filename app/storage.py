from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from pathlib import Path
import sqlite3
import numpy as np
from .vision import enrollment_template

class Store:
    def __init__(self,path):
        self.path=str(path);Path(path).parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as db:
            db.executescript('''PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS people(id TEXT PRIMARY KEY,name TEXT NOT NULL,embedding BLOB NOT NULL,model_version TEXT NOT NULL,consent_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS attendance(id INTEGER PRIMARY KEY,person_id TEXT NOT NULL REFERENCES people(id) ON DELETE CASCADE,day TEXT NOT NULL,checked_at TEXT NOT NULL,score REAL NOT NULL,UNIQUE(person_id,day));
            CREATE TABLE IF NOT EXISTS face_samples(id INTEGER PRIMARY KEY,person_id TEXT NOT NULL REFERENCES people(id) ON DELETE CASCADE,embedding BLOB NOT NULL,model_version TEXT NOT NULL);''')
    @contextmanager
    def connect(self):
        db=sqlite3.connect(self.path,timeout=10);db.row_factory=sqlite3.Row;db.execute('PRAGMA foreign_keys=ON')
        try:yield db;db.commit()
        except Exception:db.rollback();raise
        finally:db.close()
    def enroll(self,person_id,name,embedding,version):
        return self.enroll_many(person_id,name,[embedding],version)
    def enroll_many(self,person_id,name,features,version):
        embedding=enrollment_template(features)
        timestamp=datetime.now(timezone.utc).isoformat()
        with self.connect() as db:
            db.execute('INSERT INTO people VALUES (?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET name=excluded.name,embedding=excluded.embedding,model_version=excluded.model_version,consent_at=excluded.consent_at',(person_id,name,np.asarray(embedding,np.float32).tobytes(),version,timestamp))
            db.execute('DELETE FROM face_samples WHERE person_id=?',(person_id,))
            db.executemany('INSERT INTO face_samples(person_id,embedding,model_version) VALUES (?,?,?)',[(person_id,np.asarray(f,np.float32).tobytes(),version) for f in features])
    def candidates(self,version):
        with self.connect() as db:return [(r['id'],np.frombuffer(r['embedding'],np.float32)) for r in db.execute('SELECT id,embedding FROM people WHERE model_version=?',(version,))]
    def people(self):
        with self.connect() as db:return [dict(r) for r in db.execute('SELECT p.id,p.name,p.model_version,p.consent_at,COUNT(s.id) sample_count FROM people p LEFT JOIN face_samples s ON s.person_id=p.id GROUP BY p.id ORDER BY p.name')]
    def delete(self,person_id):
        with self.connect() as db:return db.execute('DELETE FROM people WHERE id=?',(person_id,)).rowcount>0
    def record(self,person_id,score,now=None):
        now=now or datetime.now(timezone.utc)
        day=now.astimezone(timezone(timedelta(hours=7))).date().isoformat()
        with self.connect() as db:
            return db.execute('INSERT OR IGNORE INTO attendance(person_id,day,checked_at,score) VALUES (?,?,?,?)',(person_id,day,now.isoformat(),score)).rowcount>0
    def attendance(self):
        with self.connect() as db:return [dict(r) for r in db.execute('SELECT p.id person_id,p.name,a.day,a.checked_at,a.score FROM attendance a JOIN people p ON a.person_id=p.id ORDER BY a.checked_at DESC')]

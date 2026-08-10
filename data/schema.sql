-- ============================================================
-- Trochilus — Database Schema
-- SQLite 3.x, WAL mode for concurrent read access
-- ============================================================

PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

-- ============================================================
-- Table: persons
-- Each modeled person/identity
-- ============================================================
CREATE TABLE IF NOT EXISTS persons (
    id              TEXT PRIMARY KEY,                     -- UUID
    name            TEXT NOT NULL,                        -- User-given alias
    created_at      TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    updated_at      TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    state           TEXT NOT NULL DEFAULT 'created',      -- created|modeling|ready|error
    source_count    INTEGER NOT NULL DEFAULT 0,           -- # of source photos uploaded
    accepted_count  INTEGER NOT NULL DEFAULT 0,           -- # after quality filtering
    thumbnail_path  TEXT,                                 -- Path to representative thumbnail
    model_path      TEXT,                                 -- Path to few-shot .pt weights
    model_metrics   TEXT,                                 -- JSON: {val_acc, val_loss, epochs, ...}
    error_message   TEXT                                  -- Last error if state='error'
);

-- ============================================================
-- Table: person_features
-- Individual source face embeddings per person
-- ============================================================
CREATE TABLE IF NOT EXISTS person_features (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id       TEXT NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    source_image    TEXT NOT NULL,                        -- Original image path
    embedding       BLOB NOT NULL,                        -- np.float32.tobytes(), (512,)
    quality_score   REAL,                                 -- 0–1 quality assessment
    created_at      TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

-- ============================================================
-- Table: reference_embeddings
-- Fused (mean+L2) reference embedding for fast Tier-1 matching
-- ============================================================
CREATE TABLE IF NOT EXISTS reference_embeddings (
    person_id       TEXT PRIMARY KEY REFERENCES persons(id) ON DELETE CASCADE,
    embedding       BLOB NOT NULL,                        -- Fused 512-d (mean+L2 norm)
    fusion_method   TEXT NOT NULL DEFAULT 'mean',         -- 'mean' | 'weighted_mean'
    num_samples     INTEGER NOT NULL,                     -- # samples fused
    updated_at      TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

-- ============================================================
-- Table: scan_sessions
-- Each batch scan operation
-- ============================================================
CREATE TABLE IF NOT EXISTS scan_sessions (
    id              TEXT PRIMARY KEY,                     -- UUID
    person_id       TEXT NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    folder_path     TEXT NOT NULL,                        -- Root folder scanned
    mode            TEXT NOT NULL DEFAULT 'precise',      -- 'fast' | 'precise'
    started_at      TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    finished_at     TEXT,
    total_images    INTEGER NOT NULL DEFAULT 0,
    images_with_faces INTEGER NOT NULL DEFAULT 0,
    total_faces     INTEGER NOT NULL DEFAULT 0,
    matched_images  INTEGER NOT NULL DEFAULT 0,
    matched_faces   INTEGER NOT NULL DEFAULT 0,
    status          TEXT NOT NULL DEFAULT 'running',      -- running|completed|cancelled|error
    error_message   TEXT,
    output_dir      TEXT                                  -- Where results were saved
);

-- ============================================================
-- Table: scan_results
-- Per-image results within a scan session
-- ============================================================
CREATE TABLE IF NOT EXISTS scan_results (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT NOT NULL REFERENCES scan_sessions(id) ON DELETE CASCADE,
    image_path      TEXT NOT NULL,                        -- Full path to scanned image
    person_id       TEXT NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    face_count      INTEGER NOT NULL DEFAULT 0,
    match_count     INTEGER NOT NULL DEFAULT 0,
    is_matched      INTEGER NOT NULL DEFAULT 0,           -- Boolean: 0 or 1
    max_confidence  REAL,                                 -- Highest confidence among all faces
    marked_path     TEXT,                                 -- Path to saved marked image
    processed_at    TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

-- ============================================================
-- Table: face_detections
-- Per-face detail within scan results
-- ============================================================
CREATE TABLE IF NOT EXISTS face_detections (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    result_id       INTEGER NOT NULL REFERENCES scan_results(id) ON DELETE CASCADE,
    face_index      INTEGER NOT NULL,                     -- 0-based index within image
    bbox_x          REAL NOT NULL,
    bbox_y          REAL NOT NULL,
    bbox_w          REAL NOT NULL,
    bbox_h          REAL NOT NULL,
    tier1_score     REAL,                                 -- Cosine similarity to reference
    tier2_score     REAL,                                 -- Few-shot model confidence
    is_matched      INTEGER NOT NULL DEFAULT 0,
    detection_conf  REAL,                                 -- MTCNN detection confidence
    quality_score   REAL
);

-- ============================================================
-- Table: app_settings
-- Key-value configuration store
-- ============================================================
CREATE TABLE IF NOT EXISTS app_settings (
    key             TEXT PRIMARY KEY,
    value           TEXT NOT NULL,
    updated_at      TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

-- ============================================================
-- Indexes
-- ============================================================
CREATE INDEX IF NOT EXISTS idx_person_features_person
    ON person_features(person_id);
CREATE INDEX IF NOT EXISTS idx_scan_results_session
    ON scan_results(session_id);
CREATE INDEX IF NOT EXISTS idx_scan_results_person
    ON scan_results(person_id);
CREATE INDEX IF NOT EXISTS idx_face_detections_result
    ON face_detections(result_id);
CREATE INDEX IF NOT EXISTS idx_scan_sessions_person
    ON scan_sessions(person_id);

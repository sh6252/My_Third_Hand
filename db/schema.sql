-- Database tables. Run once on an empty database.
BEGIN;

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE users (
    id    BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    email TEXT NOT NULL UNIQUE
);

CREATE TABLE devices (
    id       BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id  BIGINT NOT NULL REFERENCES users (id),
    type     TEXT NOT NULL,
    model    TEXT NOT NULL,
    nickname TEXT,
    archived BOOLEAN NOT NULL DEFAULT FALSE,
    -- Only a ready device is searched. daily_limit: failed because Gemini's daily limit ended.
    status   TEXT NOT NULL DEFAULT 'ready'
             CHECK (status IN ('processing', 'ready', 'failed', 'daily_limit'))
);

CREATE INDEX devices_user_id_idx ON devices (user_id);

-- Deleting a device also deletes its chunks.
CREATE TABLE chunks (
    id        BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    device_id BIGINT NOT NULL REFERENCES devices (id) ON DELETE CASCADE,
    chapter   TEXT,            -- empty when the manual has no chapter heading
    page      INTEGER NOT NULL CHECK (page > 0),
    text      TEXT NOT NULL,
    embedding VECTOR(1536)     -- filled in after the text is loaded
);

CREATE INDEX chunks_device_id_idx ON chunks (device_id);

-- Small parts of long chunks, used only for searching. The answer model gets the whole chunk.
CREATE TABLE pieces (
    id        BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    chunk_id  BIGINT NOT NULL REFERENCES chunks (id) ON DELETE CASCADE,
    text      TEXT NOT NULL,
    embedding VECTOR(1536) NOT NULL
);

CREATE INDEX pieces_chunk_id_idx ON pieces (chunk_id);

COMMIT;

-- One row per CBP ruling we've fetched (or attempted to fetch).
CREATE TABLE IF NOT EXISTS rulings (
  ruling_number TEXT PRIMARY KEY,
  collection    TEXT,
  ruling_date   TEXT,
  subject       TEXT,
  categories    TEXT,
  tariffs_json  TEXT,
  http_status   INTEGER,
  fetched_at    TEXT,
  source_stage  TEXT,
  json_path     TEXT,
  incomplete_citation_network INTEGER
);
CREATE INDEX IF NOT EXISTS idx_rulings_stage ON rulings(source_stage);
CREATE INDEX IF NOT EXISTS idx_rulings_status ON rulings(http_status);

-- Typed ruling-to-ruling edges (built by build_graph.py).
CREATE TABLE IF NOT EXISTS ruling_citations (
  citing      TEXT NOT NULL,
  cited       TEXT NOT NULL,
  edge_label  TEXT NOT NULL,
  resolved    INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (citing, cited, edge_label)
);
CREATE INDEX IF NOT EXISTS idx_rc_cited ON ruling_citations(cited);
CREATE INDEX IF NOT EXISTS idx_rc_label ON ruling_citations(edge_label);

-- Stage B: bundle assembly status per ruling.
CREATE TABLE IF NOT EXISTS bundles (
  ruling_number       TEXT PRIMARY KEY,
  bundle_dir          TEXT,
  seed                INTEGER,
  citation_count      INTEGER,
  references_resolved INTEGER,
  references_missing  INTEGER,
  built_at            TEXT,
  status              TEXT     -- 'ok' | 'gemma_failed' | 'partial'
);

-- Stage C: (product, heading, reasoning, citations) tuples.
CREATE TABLE IF NOT EXISTS tuples (
  id             INTEGER PRIMARY KEY AUTOINCREMENT,
  ruling_number  TEXT NOT NULL,
  tuple_idx      INTEGER NOT NULL,    -- 0-based position within the ruling
  product        TEXT NOT NULL,
  heading        TEXT NOT NULL,       -- final classified HTSUS heading
  reasoning      TEXT NOT NULL,
  citations_json TEXT,                -- JSON array of citation labels (e.g. ["GRI 1", "8537.10.20", "HQ 071823"])
  seed           INTEGER,
  extracted_at   TEXT,
  UNIQUE (ruling_number, tuple_idx)
);
CREATE INDEX IF NOT EXISTS idx_tuples_ruling ON tuples(ruling_number);

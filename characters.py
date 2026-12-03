"""Game-scoped identity memory. Weak evidence never updates a character's centroid."""
import sqlite3
from contextlib import closing
import numpy as np
import sherpa_onnx
from fetch_models import ASSETS, VOICES

PITCH_WINDOW = np.hanning(640)


def _voice_pool_id(voices):
    return ",".join(sorted(voices))


def _ensure_tables(con):
    con.execute("""CREATE TABLE IF NOT EXISTS characters(game TEXT, id INTEGER, vector BLOB,
                count INTEGER, voice TEXT, PRIMARY KEY(game,id))""")
    con.execute("""CREATE TABLE IF NOT EXISTS character_voices(
                game TEXT, id INTEGER, pool TEXT, voice TEXT, PRIMARY KEY(game,id,pool))""")


def pitch_band(samples):
    # Used only for initial voice palette preference. Learned embeddings determine identity.
    lags = []
    for start in range(0, len(samples)-640, 320):
        frame = samples[start:start+640]
        if np.sqrt(np.mean(frame**2)) < 0.012:
            continue
        x = (frame - np.mean(frame)) * PITCH_WINDOW
        ac = np.correlate(x, x, mode="full")[639:]
        # Earliest strong local peak avoids choosing octave multiples.
        peaks = np.flatnonzero((ac[48:211] >= ac[47:210]) & (ac[48:211] > ac[49:212])) + 48
        if peaks.size:
            strengths = ac[peaks]
            threshold = max(0.52*ac[0], 0.90*strengths.max())
            strong = peaks[strengths >= threshold]
            if strong.size:
                lags.append(16000/strong[0])
    if len(lags) < 12:
        return "uncertain"
    pitch = float(np.median(lags))
    # Adult male speech ~85-155 Hz, adult female ~165-255 Hz; keep only a narrow ambiguous band.
    # Female only with clear evidence (>185 Hz): music and effects bias game-audio pitch estimates upward.
    return "lower" if pitch < 150 else "higher" if pitch > 185 else "uncertain"


class Characters:
    def __init__(self, db, game, palette=None):
        # palette: {"lower": male voices, "higher": female voices} of the active TTS engine.
        self.db, self.game = db, game
        self.palette = palette or {"lower": VOICES[2:], "higher": VOICES[:2]}
        self.all_voices = (*self.palette["lower"], *self.palette["higher"])
        self.voice_pool = _voice_pool_id(self.all_voices)
        self.default = self.palette["lower"][0]
        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(ASSETS/"speaker/campplus.onnx"), num_threads=1)
        self.extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
        with closing(sqlite3.connect(db)) as con, con:
            _ensure_tables(con)

    def analyze(self, samples):
        if len(samples) < 10000:
            return None
        stream = self.extractor.create_stream()
        stream.accept_waveform(sample_rate=16000, waveform=samples)
        stream.input_finished()
        if not self.extractor.is_ready(stream):
            return None
        vec = np.array(self.extractor.compute(stream), dtype="<f4")
        if not np.isfinite(vec).all() or np.linalg.norm(vec) < 1e-8:
            return None
        vec /= np.linalg.norm(vec)
        return vec, len(samples), pitch_band(samples)

    def identify(self, samples):
        return self.assign(self.analyze(samples))

    def assign(self, evidence, *, persist=True):
        if evidence is None:
            return "uncertain", self.default, None
        vec, sample_count, band = evidence
        with closing(sqlite3.connect(self.db, timeout=5)) as con, con:
            if persist:
                con.execute("BEGIN IMMEDIATE")
            rows = con.execute("""SELECT c.id,c.vector,c.count,COALESCE(v.voice,c.voice)
                        FROM characters c LEFT JOIN character_voices v
                        ON v.game=c.game AND v.id=c.id AND v.pool=?
                        WHERE c.game=? ORDER BY c.id""",(self.voice_pool,self.game)).fetchall()
            ranked = sorted(((float(vec @ np.frombuffer(row[1], dtype="<f4")), row) for row in rows),
                            key=lambda x: x[0], reverse=True)
            score = ranked[0][0] if ranked else None
            if ranked and score >= 0.48:
                margin = score - ranked[1][0] if len(ranked) > 1 else float("inf")
                if margin < 0.08:
                    return "uncertain", self.default, score
                ident, blob, count, voice = ranked[0][1]
                # Avoid contaminating stored voices on borderline or competing matches.
                if persist and score > 0.65 and margin > 0.09:
                    new = np.frombuffer(blob, dtype="<f4") * min(8,count) + vec
                    new /= np.linalg.norm(new)
                    con.execute("UPDATE characters SET vector=?,count=count+1 WHERE game=? AND id=?",
                                (new.tobytes(), self.game, ident))
                if voice not in self.all_voices:
                    # Character created under another voice engine: map once to this engine's palette, keep it.
                    voice = self._pick(rows, band)
                    if persist:
                        _record_voice(con,self.game,ident,self.voice_pool,voice)
                return str(ident), voice, score
            if (score is not None and score > 0.36) or sample_count < 14400:
                return "uncertain", self.default, score
            voice = self._pick(rows, band)
            ident = 1 + max((r[0] for r in rows), default=0)
            if persist:
                con.execute("INSERT INTO characters VALUES(?,?,?,?,?)", (self.game, ident, vec.tobytes(), 1, voice))
                _record_voice(con,self.game,ident,self.voice_pool,voice)
            return str(ident), voice, score


    def _pick(self, rows, band):
        # An unclear pitch gets the male palette: under game music/effects the tracker drifted upward and gave most
        # GTA V characters female voices (evidence/gta5-live-demo-test-20261202: characters 5-12, 5 of 8 female).
        candidates = self.palette.get(band) or self.palette.get("lower") or self.all_voices
        counts = {v: sum(r[3] == v for r in rows) for v in candidates}
        # Least-used voice keeps characters distinct; palette order breaks ties (best voices first).
        return min(candidates, key=lambda v: (counts[v], candidates.index(v)))


def known_voices(db,game,allowed=VOICES):
    with closing(sqlite3.connect(db)) as con, con:
        _ensure_tables(con)
        rows=con.execute("""SELECT c.id,COALESCE(v.voice,c.voice)
                         FROM characters c LEFT JOIN character_voices v
                         ON v.game=c.game AND v.id=c.id AND v.pool=?
                         WHERE c.game=? ORDER BY c.id""",(_voice_pool_id(allowed),game)).fetchall()
        return [(ident,voice if voice in allowed else None) for ident,voice in rows]


def _record_voice(con,game,ident,pool,voice):
    con.execute("""INSERT INTO character_voices VALUES(?,?,?,?)
                ON CONFLICT(game,id,pool) DO UPDATE SET voice=excluded.voice""",(game,ident,pool,voice))


def set_voice(db, game, ident, voice, allowed=VOICES):
    if voice not in allowed:
        raise ValueError("Unknown voice")
    with closing(sqlite3.connect(db)) as con, con:
        _ensure_tables(con)
        if not con.execute("SELECT 1 FROM characters WHERE game=? AND id=?",(game,ident)).fetchone():
            raise ValueError("Unknown character")
        _record_voice(con,game,ident,_voice_pool_id(allowed),voice)


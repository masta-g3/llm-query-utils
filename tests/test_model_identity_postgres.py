from decimal import Decimal
from uuid import uuid4

from test_usage_migration import conn, migration


def test_backfill_preserves_usage_unknown_models_and_existing_metadata(conn):
    migration.apply_schema(conn)
    inputs = [
        ("openai-codex/gpt-6.1-sol", None, None),
        ("gpt-6.1-sol", None, None),
        ("openai-codex/gpt-6-sol", None, None),
        ("claude-bridge/claude-opus-5-5", None, None),
        ("other/gpt-6.1-sol", None, None),
        ("openai-codex/gpt-6.1-sol", "keep", "custom"),
    ]
    with conn.cursor() as cur:
        for model, original, provider in inputs:
            cur.execute("""INSERT INTO papers.token_usage_logs
                (id,tstp,model_name,original_model_name,provider,process_id,
                 prompt_tokens,completion_tokens,total_cost)
                VALUES (%s,now(),%s,%s,%s,'task',100,20,0.25)""",
                (str(uuid4()), model, original, provider))
        cur.execute("SELECT id,tstp,process_id,prompt_tokens,completion_tokens,total_cost FROM papers.token_usage_logs ORDER BY id")
        before = cur.fetchall()
    preview = migration.backfill_model_identity(conn)
    assert preview["matched"] == 3 and preview["updated"] == 0
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM papers.token_usage_logs WHERE original_model_name IS NOT NULL")
        assert cur.fetchone()[0] == 1
    assert migration.backfill_model_identity(conn, apply=True)["updated"] == 3
    assert migration.backfill_model_identity(conn, apply=True)["updated"] == 0
    with conn.cursor() as cur:
        cur.execute("SELECT id,tstp,process_id,prompt_tokens,completion_tokens,total_cost FROM papers.token_usage_logs ORDER BY id")
        assert cur.fetchall() == before
        cur.execute("SELECT original_model_name,provider FROM papers.token_usage_logs WHERE model_name='gpt-6.1-sol' ORDER BY provider NULLS LAST")
        assert cur.fetchall() == [("openai-codex/gpt-6.1-sol", "openai-codex"), (None, None)]
        cur.execute("SELECT model_name FROM papers.token_usage_logs WHERE provider='custom'")
        assert cur.fetchone() == ("openai-codex/gpt-6.1-sol",)
        cur.execute("SELECT sum(total_cost),sum(prompt_tokens),count(*) FROM papers.token_usage_logs")
        assert cur.fetchone() == (Decimal('1.50'), 600, 6)

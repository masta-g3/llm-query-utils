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
        # Rows written after migration 002 carry their raw name as original_model_name.
        ("claude-code/claude-opus-5-5", "claude-code/claude-opus-5-5", None),
        ("other/gpt-6.1-sol", None, None),
        ("openai-codex/gpt-6.1-sol", "keep", "custom"),
    ]
    with conn.cursor() as cur:
        for model, original, provider in inputs:
            cur.execute("""INSERT INTO ops.token_usage_logs
                (id,tstp,model_name,original_model_name,provider,process_id,
                 prompt_tokens,completion_tokens,total_cost)
                VALUES (%s,now(),%s,%s,%s,'task',100,20,0.25)""",
                (str(uuid4()), model, original, provider))
        cur.execute("SELECT id,tstp,process_id,prompt_tokens,completion_tokens,total_cost FROM ops.token_usage_logs ORDER BY id")
        before = cur.fetchall()
    preview = migration.backfill_model_identity(conn)
    assert preview["matched"] == 4 and preview["updated"] == 0
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM ops.token_usage_logs WHERE original_model_name IS NOT NULL")
        assert cur.fetchone()[0] == 2
    assert migration.backfill_model_identity(conn, apply=True)["updated"] == 4
    assert migration.backfill_model_identity(conn, apply=True)["updated"] == 0
    with conn.cursor() as cur:
        cur.execute("SELECT id,tstp,process_id,prompt_tokens,completion_tokens,total_cost FROM ops.token_usage_logs ORDER BY id")
        assert cur.fetchall() == before
        cur.execute("SELECT original_model_name,provider FROM ops.token_usage_logs WHERE model_name='gpt-6.1-sol' ORDER BY provider NULLS LAST")
        assert cur.fetchall() == [("openai-codex/gpt-6.1-sol", "openai-codex"), (None, None)]
        cur.execute("SELECT model_name FROM ops.token_usage_logs WHERE provider='custom'")
        assert cur.fetchone() == ("openai-codex/gpt-6.1-sol",)
        cur.execute("SELECT sum(total_cost),sum(prompt_tokens),count(*) FROM ops.token_usage_logs")
        cur.execute("SELECT original_model_name,provider FROM ops.token_usage_logs WHERE model_name='claude-opus-5-5' ORDER BY provider")
        assert cur.fetchall() == [("claude-bridge/claude-opus-5-5", "claude-bridge"), ("claude-code/claude-opus-5-5", "claude-code")]
        cur.execute("SELECT sum(total_cost),sum(prompt_tokens),count(*) FROM ops.token_usage_logs")
        assert cur.fetchone() == (Decimal('1.75'), 700, 7)

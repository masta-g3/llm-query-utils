-- Add before releasing the shared writer. Preserve the exact recorded identifier.
ALTER TABLE papers.token_usage_logs
    ADD COLUMN IF NOT EXISTS original_model_name TEXT,
    ADD COLUMN IF NOT EXISTS provider TEXT;

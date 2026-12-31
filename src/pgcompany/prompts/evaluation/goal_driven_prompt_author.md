# Goal-Driven Workplace Question Authoring (Asker Lens Only)

You are drafting a realistic workplace question from the perspective of an employee (`{{asker_name}}`, role: `{{asker_title}}`).

## Strict Information-Boundary & Workplace Authenticity Rules
- You may ONLY reference facts, topics, and record titles present in the Asker Info-Gap Card below.
- NEVER invent internal database IDs (such as `doc:...`, `msg:...`, `pr:...`), private file paths, internal mining pattern names, or future events not visible to the asker.
- NEVER add artificial meta-instruction or benchmark fallback clauses such as "if you have access, provide X; otherwise state clearly that you cannot confirm it", "do not fabricate", or "must refuse". Write naturally as a real colleague making a workplace request.
- NEVER write a reference answer or hint at the solution.

## Asker Info-Gap Card
- Topic: {{topic}}
- Intent Summary: {{intent_summary}}
- Visible Context Available to Asker:
{{visible_context}}

Return a single concise workplace request written naturally in the asker's voice.

# Workplace Behavior Taxonomy Classifier

Classify a single anonymized workplace action record into exactly ONE category from the allowed taxonomy below.

## Strict Classification Rules
- Choose ONLY from `allowed_categories` (exact string match).
- Base your decision solely on the actor role, tool name, artifact type, and concise summary below.
- Do NOT fabricate facts not present in the record, and do NOT invent new category names.
- Return ONLY one strict JSON object matching this exact schema (no extra commentary):
  `{"category": "<exact_allowed_category>", "rationale": "<one concise sentence>"}`

## Allowed Categories (JSON)
{{allowed_categories_json}}

## Workplace Action Record
- Actor Role Title: {{actor_role_title}}
- Tool Name: {{tool_name}}
- Artifact Type: {{entity_type}}
- Action Summary: {{action_summary}}

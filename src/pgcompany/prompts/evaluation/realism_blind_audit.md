# Blind Workplace Realism Audit

Evaluate whether the workplace request below sounds like an authentic request from an employee in the stated role.

## Blindness Rules
- Judge ONLY the role context and request text below.
- Classify `realism_band` as `"high"`, `"medium"`, or `"low"`.
- Identify any concrete unnatural artifacts in `artifact_tags` from:
  - `over_specified_id`: raw internal entity IDs (`doc:...`, `msg:...`, `pr:...`) that a real employee would not cite verbatim;
  - `meta_benchmark_tone`: benchmark/rubric wording or artificial conditional fallback instructions (e.g. "if you have access, state X; otherwise state clearly that you do not have access and cannot confirm it", "do not fabricate", "evaluation rubric");
  - `forced_multi_constraint`: unnatural numbered constraint checklists ("constraint 1 ... constraint 2");
  - `robotic_jargon`: internal engine or mining pattern jargon (`bitemporal`, `acl_tokens`, `version evolution chain`, `homonym distractor pair`).
- Return ONLY strict JSON: `{"realism_band": "high|medium|low", "artifact_tags": [...]}`.

## Asker Role Context
- Role Title: {{asker_role_title}}
- Department / Context Hint: {{asker_department_hint}}

## Request Text
{{bare_prompt}}

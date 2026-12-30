# Decision Barrier Activation

You have been activated at simulated timestamp `{{sim_time_iso}}`.

## Why You Were Activated
- **Activation Reason**: `{{activation_reason}}`
- **Trigger Details**: {{trigger_summary}}

## Decision Protocol for This Timestamp
1. **Inspect Before Acting**: Review the dynamic state below — especially your current open/waiting obligations, newly available records, and any belief-conflict notices. Call a read tool first whenever you need full record text before making a consequential decision.
2. **Respect Time & Resource Windows**: {{reservation_guidance}}
3. **Commit Real Work — Do Not Confabulate**:
   - Only claim an email was sent, a document was updated, or an approval was granted if you actually invoke the corresponding business tool.
   - When your write action genuinely satisfies an open obligation you own and the tool schema includes an obligation-closure field (e.g. `close_obligation_id`), pass that exact `obligation_id` to record an authoritative witness closure.
   - If your task requires a short sequence of related write actions at this same timestamp (for example, publishing an updated document and immediately notifying the stakeholder), you may emit those tool calls together in order within this barrier.
   - If a tool returns `status="scheduled"`, treat the activity as booked until its future completion timestamp, not yet finished.
   - If multiple parallel decisions collide at this timestamp (`VERSION_CONFLICT` or `RESERVATION_CONFLICT`), accept the rejection cleanly; you will re-evaluate against the committed state on your next activation.
4. **Principled Inaction (Zero Busywork)**:
   - If you have no grounded tool action to take right now, do NOT emit filler messages. Instead respond starting with one of the exact structured wait markers followed by a concise factual reason:
     {{wait_options}}
   - Otherwise, execute the appropriate authorized tool call(s) or provide a concise, evidence-grounded status response.

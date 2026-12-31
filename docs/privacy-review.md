# Privacy and provenance review for operators

Reviewed 2026-12-30 for a single-user loopback installation. This is an engineering record. It does not determine which laws apply or certify a deployment.

## Data flows and controls

| Operation | Data and destination | Control and remaining exposure |
|---|---|---|
| Archive | User messages, replies, timestamps, corrections, notes, imported text and local indexes in SQLite | Use a private OS account and encrypted volume. New POSIX archive and backup files use owner-only permissions. Existing permissions are unchanged. There is no application-layer database encryption or multi-user authentication. |
| Import | Selected file from browser to loopback. Preview held temporarily in server memory | One-use ticket, preview selection and authority confirmation. No provider login, model call or automatic link fetching. A checkbox records a choice during the request. It cannot establish rights over other people's data. |
| Generation | Current message and selected history to configured provider or loopback endpoint | Check the destination shown before sending. The browser warns on a switch from a different prior provider in a non-sample exchange. The server blocks hosted sends in linked local-only chats. A normal chat may contain sensitive earlier replies. Use a new chat to separate histories or launch with `--offline-only` to block hosted model connections. |
| Embeddings | Query and eligible source text to the configured local server | Embeddings are optional. Cross-chat retrieval and its additional indexing require explicit startup choice. Imported chats and their continuations stay out. Turning off embeddings stops future jobs after revocation checks. Existing vectors remain with the archive. Independently operated model servers can log or forward input. |
| Diagnostics | Local bounded request metadata, hashes, provider counts where available, optional full last requests | See [retention and exports](chat-portability.md#control-diagnostics). The loopback HTTP handler suppresses access logging. No automatic telemetry upload. A digest can be linked to sensitive data. |
| Export and recovery | Selected categories to browser downloads, verified backup to a user-chosen path | Files are plaintext. Check local access and cloud sync. Restores can bring back old data and settings. Reapply later deletions and preferences before resuming use. |
| Agent workflows | Separate approval history, project materials, tools and local processes | Read [agent-mode limits](agent-mode.md). Chat clearing does not purge the audit history. Code running under the user's account can access files and the network. |

Do not expose the loopback service through a proxy or share it between untrusted users. Other processes with access to this account or service can reach the archive. A browser origin check and session identifier do not authenticate a person.

## Handling requests and incidents

1. Identify the archive, affected individual, processing purpose and responsible operator. If operating for others, verify identity and authority before disclosing or deleting data. Avoid collecting unrelated documents. Search both imported and native records, including replies that repeat a source.
2. Inspect the matching records, provenance, corrections and linked destinations. Use the narrowest export. Review it for third-party material. The category export covers the local user's records and is unsuitable for an unreviewed disclosure about one person in a shared dataset.
3. For a correction, link an earlier exchange to its replacement. This preserves the original history. Imported versions are read-only. Remove an incorrect import and import an authorized revision. For erasure, delete the applicable native chat, imports and any surviving continuations or copies separately. Clear diagnostics as appropriate. Reopen and verify search results, dependent records and exports.
4. Review backups, browser downloads, open tabs, other devices, providers and separate agent logs. Document residual copies, applicable holds, expiry dates and actions on restore. SQLite [secure_delete](https://www.sqlite.org/pragma.html#pragma_secure_delete) is enabled on chat connections. It cannot guarantee removal from full-text shadow tables, journals, snapshots, storage hardware or prior copies.
5. On suspected disclosure, stop the affected endpoint, contain access, revoke exposed credentials, preserve only necessary evidence and assess affected records and recipients. Escalate to the responsible operator for time-sensitive notification decisions. Verify remediation before restarting. Do not include private chat text or keys in bug reports.

## Decisions before distribution or hosted use

Record the decision, responsible person, evidence, date and next review for each applicable market and use. The following references identify review topics. No market or legal role has been assumed.

- Map the service operator, purposes, recipients, lawful bases, sensitive information, age limits, processor contracts and transfers. Assess notice, access, correction, erasure, restriction, objection, portability, security, incident handling and impact assessment under the [GDPR, especially Articles 2–6, 9, 12–22, 25, 28 and 32–35 and Chapter V](https://eur-lex.europa.eu/eli/reg/2016/679/oj/eng).
- Compare actual collection, retention and disclosures against the [FTC business security guidance](https://www.ftc.gov/business-guidance/resources/protecting-personal-information-guide-business). Screen state coverage, exemptions, request handling, opt-outs and appeals by market, including [Indiana](https://www.in.gov/attorneygeneral/consumers/dataprivacy-complaints/cdpa) and [California](https://cppa.ca.gov/faq.html). Assess children's, health, education and workplace uses separately.
- Classify the AI system, intended use and provider or deployer role. Review [EU AI Act Article 50](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-50) including applicability, timing, exceptions, user notices and output marking. The UI labels generated replies and structured native exports mark their origin. A pasted passage can lose those labels. No durable watermark or interoperable authenticity guarantee is claimed.
- Use [W3C PROV](https://www.w3.org/TR/prov-dm/) to review source, activity and actor relationships. Distinguish outside assertions, observed dispatches, locally committed turns and user annotations. Flicker uses a project-specific JSON schema. Provider authorship, authenticity, causal use of evidence and permission to redistribute require independent evidence.
- Confirm encryption and recovery arrangements, permission reviews, deletion timelines, support access, notices, incident contacts, provider terms and any proposed secondary use. Have qualified reviewers assess the actual deployment and record unresolved risks before making a compliance claim.

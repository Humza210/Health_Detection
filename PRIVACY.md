# Privacy & Compliance Posture

Tessera is a **research and decision-support platform**. This document
explains what data Tessera collects, where it is stored, what laws
apply, and what we do and do not claim about compliance.

> **Scope of this document.** Everything below covers the **Telehealth**
> module only — licensed clinicians running telehealth sessions. Two
> other modules ship and are **not** covered here:
>
> * **Adolescent** (`/api/v1/adolescent/*`, live in the UI) screens
>   high-school students. It processes minors' face and voice data,
>   which brings FERPA, COPPA and state student-privacy law into scope
>   on top of the regimes below. Its data classes, retention and consent
>   model are not yet documented.
> * **Neuro** (`/api/v1/neuro/*`, API-only) processes voice and video
>   for Parkinson's screening.
>
> Documenting both is an open task and a prerequisite for the BAA
> roadmap at the end of this file.

> **TL;DR.** Tessera is **not** a HIPAA-certified product. The
> architecture is designed to support a HIPAA / BAA path once a Business
> Associate Agreement is in place. Until then, do not use Tessera
> with PHI from any covered entity.

---

## What Tessera processes (Telehealth module)

| Data class | Where it comes from | Where it lives |
|---|---|---|
| Webcam frames (during a session) | Browser → backend | Not persisted — processed in-memory and discarded |
| Facial-emotion CNN outputs | Backend inference on frames | MongoDB (`sessions.frames`) |
| Session audio (optional) | Browser MediaRecorder → backend | **Deleted immediately after Whisper STT runs** |
| Session transcript (if audio enabled) | Local Whisper STT | MongoDB (`sessions.transcript`) |
| Clinical notes (clinician + AI draft) | Clinician input + Claude API | MongoDB (`sessions.notes` / `note_draft` / `note_final`) |
| PHQ-9 / GAD-7 scores | Clinician-entered | MongoDB (`assessments`) |
| Client pseudonyms | Clinician-entered | MongoDB (`clients`) |
| Consent attestations | Clinician's checkbox click | MongoDB (`sessions.consent` with timestamp) |

In this module we **do not** collect, store, or transmit:
- Patient real names, SSN, address, DOB, contact info
- Insurance information
- Diagnosis codes (ICD/DSM)
- Audio bytes after transcription
- Raw video stream (only sampled frames)

---

## Applicable regulations

Tessera's architecture is designed with these regimes in mind:

### Federal (US)

- **HIPAA (45 CFR Parts 160 & 164)** — applies when a covered entity
  (licensed therapist, clinic, hospital) uses Tessera to process PHI.
  Tessera would act as a Business Associate under §160.103. A BAA is
  required before any such use; one is not currently signed.
- **42 CFR Part 2** — applies if Tessera is used in a federally-funded
  substance-use-disorder treatment program. Additional consent
  requirements beyond HIPAA. Tessera is not currently 42 CFR-Part-2
  certified — do not use in that context.

### State

- **Illinois — Biometric Information Privacy Act (740 ILCS 14)**.
  Facial geometry / scans of face geometry are biometric identifiers.
  Written informed consent is required *before* collection. Sale,
  disclosure without consent, and undisclosed retention are barred. The
  facial-emotion CNN processes biometric data; the consent gate captures
  attestation that informed consent has been obtained.
- **Illinois — Eavesdropping Statute (720 ILCS 5/14-2)**. Two-party
  consent for audio recording of private conversations. Tessera's
  consent gate requires explicit patient audio consent before audio
  capture is enabled.
- **California — CCPA / CPRA**. Right to access, right to delete, right
  to opt out of sale. Sensitive personal data (including biometric)
  carries extra protections. Tessera supports right-to-delete via the
  `DELETE /api/v1/telehealth/sessions/{id}` and
  `DELETE /api/v1/telehealth/sessions/{id}/transcript`
  endpoints; client / session data is owner-scoped (no cross-tenant
  access).
- **California — Invasion of Privacy Act §632**. Two-party consent for
  audio recording. Same gate as Illinois.
- **Massachusetts, Maryland, Pennsylvania, Washington, others** —
  two-party-consent recording states. Same gate.
- **Texas — CUBI Act** & **Washington biometric law** — additional
  biometric-data restrictions in line with BIPA.
- **Illinois MHDDCA (Mental Health and Developmental Disabilities
  Confidentiality Act)** — stricter protections than HIPAA for mental
  health records in Illinois. Owner-scoped access already aligns; do not
  use Tessera with MHDDCA-covered records without further review.
- **New York SHIELD Act** — reasonable security safeguards for private
  information. Encryption in transit (TLS) is enforced; encryption at
  rest depends on the MongoDB Atlas cluster configuration (see Operator
  controls below).

### Outside the US

- **GDPR / UK-GDPR** — Tessera is not currently configured for EU
  data residency. Do not use with EU patients without explicit review.
- **PIPEDA (Canada)** — similar posture.

---

## What the technical controls do today

| Control | Status |
|---|---|
| TLS in transit | ✅ Required (DO HTTPS) |
| Encryption at rest | 🟡 Depends on operator's MongoDB Atlas tier (enabled by default on Atlas) |
| Owner-scoped data access (no cross-tenant reads) | ✅ Every query is scoped by `user_id` |
| Authentication (JWT, bcrypt-hashed passwords) | ✅ |
| Per-session consent attestation, audit-stamped | ✅ |
| Audio bytes deleted after STT | ✅ Implemented in `services/transcriber.py` |
| Audio recording refused without `audio_consent=True` | ✅ Server-side enforced in `/api/v1/telehealth/sessions/{id}/transcribe` |
| Right to delete a transcript | ✅ `DELETE /api/v1/telehealth/sessions/{id}/transcript` |
| Right to delete a session | ✅ `DELETE /api/v1/telehealth/sessions/{id}` |
| Right to delete a client | ✅ `DELETE /api/v1/telehealth/clients/{id}` |
| Audit log of who accessed what | ❌ Not implemented yet — open task |
| Automatic session timeout | ❌ JWT expiry only (60 min default) |
| Multi-factor authentication | ❌ Not implemented |
| Penetration testing | ❌ Not performed |
| HITRUST or SOC 2 certification | ❌ Not certified |
| BAA template available | ❌ Not drafted — see roadmap below |

---

## What Tessera does NOT claim

- Tessera is **not** HIPAA-compliant in a certified sense. The
  technical safeguards align with the HIPAA Security Rule's
  *Addressable* and *Required* implementation specs in many places, but
  there is no audit, no signed BAA, and no breach-notification process
  yet.
- Tessera is **not** a medical device under FDA classification. The
  CNN outputs are described affect observations, not diagnoses.
- Tessera does **not** make clinical recommendations. The AI clinical
  note drafter produces a *draft* that the licensed clinician reviews,
  edits, and signs as the responsible party.

---

## Roadmap to a HIPAA / BAA-ready posture

These items are required before Tessera can responsibly handle PHI
under a signed BAA:

1. Audit log of every read/write of session, transcript, client, note,
   and assessment.
2. Encryption-at-rest verification + key-management policy.
3. Disaster recovery and breach-notification procedure.
4. Penetration test and remediation report.
5. Multi-factor authentication for clinician accounts.
6. Signed BAA template + DPA (Data Processing Addendum).
7. Subprocessor list (Anthropic for note drafting; the operator's
   MongoDB Atlas region; DigitalOcean's hosting region) with each
   subprocessor's BAA on file.
8. Designation of a HIPAA Privacy Officer and Security Officer.
9. Documented workforce HIPAA training.
10. Risk analysis under §164.308(a)(1)(ii)(A) and ongoing risk
    management.

---

## Operator (deployer) responsibilities

The operator running Tessera for clinicians is responsible for:

- Configuring MongoDB Atlas with encryption at rest enabled and a
  reasonable backup policy.
- Setting `JWT_SECRET_KEY` to a long random value and rotating it
  periodically.
- Restricting Atlas Network Access to known IPs (DO egress) once the
  pilot stabilises, rather than `0.0.0.0/0`.
- Setting `ANTHROPIC_API_KEY` only if the AI note drafter is in use; the
  operator must obtain a BAA from Anthropic separately if PHI is sent in
  the drafter request.
- Communicating data-handling practices to the clinicians using the
  platform.

---

## Clinician (end-user) responsibilities

The licensed clinician using Tessera is responsible for:

- Obtaining informed written consent from each patient for
  webcam-based affect analysis (BIPA + HIPAA).
- Obtaining explicit verbal or written consent for audio recording
  (state two-party-consent laws).
- Documenting both consents in the patient's chart, separate from the
  in-app attestation.
- Reviewing every AI-generated note before treating it as a clinical
  record.
- Reporting any data-handling incident to the operator immediately.

---

## Contact

This is a research demo. There is no privacy officer designated yet. If
you find a privacy or security issue, open a GitHub issue *without*
including PHI and we will respond.

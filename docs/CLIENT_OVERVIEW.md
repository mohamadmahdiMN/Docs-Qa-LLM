# Client overview: documentation Q&A over your own documents

## What this kind of system does

It answers questions using only documents you provide — product manuals,
support articles, internal policies, onboarding guides. A search step first
finds the most relevant passages locally, then an AI model writes a short
answer using only those passages and cites them, so the reader can check the
source text beside the answer. If the documents do not contain the answer, it
says so instead of guessing.

For a business this fits questions staff or customers repeatedly ask, where
the answer must come from your documents and be verifiable: "How do I reset
X?", "What does the warranty cover?", "Which plan includes Y?"

## What it needs from you

- **Documents** in a readable form (Markdown, HTML, or text export works best).
- **One named owner** who keeps the documents current; outdated documents
  produce outdated answers.
- **An AI provider account paid by you** (for example a Gemini API key). The
  search runs on your own machine/server; only the final question + top
  passages are sent to the AI provider to write the answer.
- **A place to host it** (a small server or a hosted app platform) and a
  decision on who may use it (public, logged-in staff, or internal only).

## Typical delivery

1. Documents are collected and split into searchable passages.
2. A local search index is built (meaning-based search plus keyword search).
3. The answer interface is set up with your branding and your rules
   (for example: "answer only from these documents, cite every claim").
4. A test set of real questions — including questions the documents cannot
   answer — is scored, and weak spots are fixed before launch.
5. Deployed with usage limits and error reporting, then handed over with
   instructions for updating the documents.

## Risks to plan for

- **Wrong answers can still happen.** Citations make answers checkable, not
  infallible. Keep a human review path for consequential decisions.
- **Confidential documents leave your network.** The AI provider receives the
  question and the matched passages. Choose the provider, region, and data
  retention terms accordingly — and never index documents you are not allowed
  to send to a third-party API.
- **Provider availability and quotas.** Free tiers have daily limits; paid
  plans change this but add cost per question. The system degrades to showing
  the matched passages when the AI service is unavailable.
- **Freshness and language.** Answers are only as good as the document
  version indexed. The current system covers one documentation version, in
  English.

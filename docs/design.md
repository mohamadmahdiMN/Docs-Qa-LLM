# Design plan: FastAPI docs Q&A

## Brief

A question-and-answer tool for the FastAPI documentation. The audience is developers,
plus clients or recruiters deciding in about 20 seconds whether this work is careful.
The primary job is: ask a question, get an answer they can trust, and see the proof.

The tone is light, cool, calm, and precise — a technical instrument, not a marketing page.

## Color

Five core values. Any lighter or muted tint is an alpha layer of `ink` or `highlight`
over `base`/`surface`, so the palette never grows unofficial colors.

| Role | Name | Hex | Used for |
|---|---|---|---|
| Base | Cool mist | `#F3F7F7` | Page background |
| Surface | Paper white | `#FFFFFF` | Question box, source notes, quiet notices |
| Ink | Deep ink | `#102327` | All text, rules, labels |
| Accent | FastAPI deep teal | `#00796B` | Ask button, focus ring, links, the one strong rule |
| Highlight | Warm amber | `#FFD58A` | Citation badges and matching text only |

Text contrast (WCAG 2.1):

| Pair | Ratio | Result |
|---|---:|---|
| Ink `#102327` on base `#F3F7F7` | 15.06:1 | AA / AAA |
| Ink `#102327` on surface `#FFFFFF` | 16.26:1 | AA / AAA |
| White on accent `#00796B` (Ask button) | 5.32:1 | AA normal text |
| Accent `#00796B` on base `#F3F7F7` | 4.93:1 | AA normal text |
| Ink `#102327` on highlight `#FFD58A` | 11.72:1 | AA / AAA |
| Ink at 72% over base (secondary copy) | ~5.8:1 | AA normal text |

Amber never carries body text alone; it is a background behind ink-colored citation
numbers or a `<mark>` highlight.

## Type

- **Display:** Bricolage Grotesque (Google Fonts), weights 600–700. Used only for the
  hero headline and major section headings.
- **Body:** IBM Plex Sans (Google Fonts), weights 400/500/600. Used for the question,
  answers, interface copy, source text, and buttons.
- **Monospace:** system monospace stack only for real code and file paths (for example
  source file names). Never used for decorative labels.

Scale: hero 3.5rem desktop / 2.35rem mobile, body answer 1.125rem / 1.7 line height,
UI copy 0.95rem, source note 0.9rem. Measure is capped at 65 characters on the answer.

## Layout

Desktop at 1440 px (content max 1120 px, centered):

```text
┌──────────────────────────────────────────────────────────────────────────┐
│  Ask the FastAPI docs                                             (H1)   │
│  Answers come only from the documentation, and every answer shows ...   │
│                                                                          │
│  ┌────────────────────────────────────────────────────┐  ┌──────────┐   │
│  │ Ask a question about FastAPI...                     │  │   Ask    │   │
│  └────────────────────────────────────────────────────┘  └──────────┘   │
│  Try an example: How do I add CORS...  How do I create a dependency... │
│                                                                          │
│  ──────────────────────────────────────────────────────────────────────  │
│  Answer (max 65ch)                         Sources (margin notes)        │
│  To configure CORS, use CORSMiddleware     [1] cors.md  CORS             │
│  [1]. The steps are...                       Show passage  ▸ collapsed   │
│  ...                                        [2] ...                      │
│                                                                          │
│  ──────────────────────────────────────────────────────────────────────  │
│  How this works                                                          │
│  1 Find passages.  2 Answer with citations.  3 Check the sources.        │
│  92.5% correct   0.0% hallucination   100% refusal accuracy              │
│  Measured on 50 test questions.                                          │
│  Questions asked this session: 0/10   Questions today (shared): 0/200    │
└──────────────────────────────────────────────────────────────────────────┘
```

Mobile at 375/390 px:

```text
┌──────────────────────────────┐
│ Ask the FastAPI docs         │
│ Answers come only from the   │
│ documentation, and every ... │
│ ┌──────────────────────────┐ │
│ │ Ask a question...        │ │
│ └──────────────────────────┘ │
│ ┌──────────────────────────┐ │
│ │           Ask            │ │
│ └──────────────────────────┘ │
│ Try an example               │
│ How do I add CORS...         │
│ How do I create a ...        │
│ ──────────────────────────── │
│ Answer (65ch max, full width)│
│ ...                          │
│ ──────────────────────────── │
│ Sources (stacked below)      │
│ [1] cors.md  CORS            │
│     Show passage (collapsed) │
│ ──────────────────────────── │
│ How this works               │
│ 1 ... 2 ... 3 ...            │
│ Evidence strip (wraps)       │
└──────────────────────────────┘
```

Alignment rules:

- One left edge for the hero, question box, answer, "How this works", and status line.
- Question box and Ask button share a bottom baseline on desktop; the button stacks full
  width on screens under 700 px. Example suggestions wrap under the box, left aligned.
- Answer and sources align at the top. Desktop split is roughly 7:5 with a 56 px gutter
  and a single hairline rule between them; mobile puts sources below the answer.
- The answer column stays under 65 characters per line; the page never exceeds the
  viewport width (no horizontal scrolling at 375 px).
- One radius scale: 6 px for citation badges and small controls, 10 px for inputs and
  buttons, 14 px for quiet panels/source surfaces. No pill buttons and no mixed radii
  for the same role.
- The result slot reserves vertical room on desktop so the answer appearing does not
  shift the hero or the question box.

## Principles

1. **One memorable element: the question box.** It is large, calm, and confident, with a
   visible teal focus ring and plenty of space around it. It is the first and strongest
   thing a visitor sees.
2. **Everything else is quiet.** Flat colors, hairline rules, no shadows, no gradients,
   no decorative labels, no icons or arrows, no animation on load. The page reads like a
   well-set technical document.
3. **Proof sits beside the claim.** Citations become small amber inline badges, and the
   matching source passages sit in margin notes numbered to match. On mobile they stack
   directly below the answer.
4. **Honest states.** "Not in the documentation" is a plain result with working examples,
   not a red error. AI-unavailable still shows the retrieved passages. Limits state what
   happened and when they reset, without apology.
5. **Motion only answers action.** Only the answer appearing and a source passage
   expanding respond to the visitor, in under 200 ms; all motion is disabled under
   `prefers-reduced-motion: reduce`.

## Review against generic defaults

The first draft leaned on a few familiar patterns; these are the revisions:

- **Cream background + serif + terracotta:** Not used. Base is a cool mist `#F3F7F7`,
  display is a grotesque (Bricolage Grotesque), and the accent is deep teal.
- **Near-black background + one neon accent:** Not used. The theme is light and cool;
  ink is deep blue-green and teal is a restrained fill, with no glow.
- **Identical rounded cards with the same soft shadow everywhere:** Removed. There are no
  shadowed cards. Source notes use a left rule and a flat surface; sections are separated
  by whitespace and hairlines. Radius roles differ by element.
- **ALL-CAPS tracked labels above headings:** Removed from the plan. Every label is
  sentence case with normal tracking; there are no eyebrows above headings.
- **"WORD — fragment" labels:** Section headings are plain phrases. I initially sketched
  "SOURCES — cited passages" as a margin-note header and replaced it with the plain
  heading "Sources". Citation rows keep the file name and passage heading as separate
  scan targets rather than a label pattern.
- **Arrows added to buttons:** Removed. Buttons say "Ask" and use the example question as
  their label; disclosure uses a text `+`/`−` control only on the source passage.
- **Gradient washes as decoration:** Removed. No gradients anywhere; the only color
  blocks are the teal Ask button and amber citation badges.
- **Fade-and-slide animations on every section:** Removed. No load animations. Only a
  short opacity transition on answer arrival and source opening, under 200 ms, and none
  when reduced motion is requested.
- **Accenting a single word in the headline:** Removed. "Ask the FastAPI docs" is set
  entirely in ink; the teal lives in the question box focus state and Ask button.
- **Numbered markers on things that are not a sequence:** Kept only where numbering is
  real: citation badges match `[1]`, `[2]` in the answer text, and the three "How this
  works" steps run in order. Source notes and examples are not numbered for decoration.

## Phase 3 review

Screenshots live in `docs/screenshots/` at 1440 px and 390 px for home, an answered
question, "Not in the documentation", and the AI-unavailable fallback.

Critique against this plan and fixes made:

1. **Mobile question form broke the wireframe.** The input wrapper kept its desktop
   flex-basis in column mode, leaving a 64 px gap, and the Ask button stayed 112 px
   wide. Fixed by resetting child flex bases on mobile and stretching the button full
   width. The input text size was also lowered to 16 px on mobile.
2. **Stray rules around sources.** Streamlit's expander details added a top border above
   the source notes and fallback passages. Removed it so the margin notes rely only on
   the left rule and row hairlines.
3. **Long source headings wrapped badly on mobile.** The em dash was left dangling at
   the end of the file name line. Hidden the dash under 760 px so the heading wraps
   cleanly under the file name.

Decoration removed: the teal dot before loading status text. The plain status sentence
carries the state on its own.

Verified: no horizontal scrolling at 390 px, teal focus ring on the question box and
keyboard focus outlines on controls, and reduced-motion disables transitions/animations.

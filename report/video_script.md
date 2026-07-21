# Video Explainer Script (5–8 min)

Screen-record your terminal and report directly — no slides required. Say
the narration lines in your own words; don't read them verbatim if it
sounds stiff. Show the real terminal output where marked.

---

## 1. What it reallocates (0:00–1:00)

"This is a driver-capacity reallocation engine for a DoorDash-style delivery
network. It looks at a month of real order data — 20,000 orders, 56
regions, over 9,000 drivers — and recommends moving driver capacity from
region-and-hour blocks that look over-staffed to blocks that look
under-staffed, based on how many orders each driver is handling. Here's the
objective in one sentence: move capacity from low orders-per-driver blocks
toward high orders-per-driver blocks, to reduce delivery time under a fixed
driver pool."

**[SHOW]** `python3 src/engine.py` running live, output scrolling.

---

## 2. How it's built to doubt itself (1:00–2:00)

"Before this tool trusts anything, the data has to pass a validation gate.
I found something a prior cleaning pass on this exact dataset missed:
three orders where the driver arrives at the restaurant before the
restaurant even confirmed the order — a timestamp that's physically
impossible. That's a real defect the earlier pass didn't check for."

**[SHOW]** `python3 src/gigo_gate.py` output, point at the
"timestamp_order_violation" line.

"I also ran a bias audit. Small, low-volume regions pass the tool's
confidence threshold only 4% of the time — versus 63% for large regions.
That's a 14-times gap in whether a region is even eligible to get help,
purely because of how much data it generates."

**[SHOW]** `bias_audit.py` output — the gate-pass-rate-by-bucket numbers.

---

## 3. The most surprising failure I found (2:00–4:00)

"Here's the part that actually matters most. The whole engine assumes: more
orders per driver means drivers are stretched thin, which means delivery
gets slower, which means that block needs more drivers. I tested that
assumption directly — correlated the tool's own pressure score against real
delivery times."

**[SHOW]** `causal_analysis.py` running live — let the Rung 1/2/3 output
print in full.

"The correlation is negative. Point-three-six-five, negative. That's the
wrong sign. The blocks the tool ranks as most 'stressed' — a spot in
Whistler, British Columbia, a spot in Scranton — are not the slowest blocks
in the network. Some of them are faster than average. I checked whether
time-of-day explains it — it doesn't, I controlled for that and the number
barely moved. I checked whether it's just bigger regions running hotter —
partial explanation, not the whole story.

So the honest answer is: this tool's core signal does not currently
measure what it claims to measure. If I shipped this as-is, it would
recommend moving real driver capacity toward blocks that don't actually
need it more.

And separately — completely by accident, while checking for that — I found
that two regions, Las Vegas and Memphis, have their entire month of order
activity crammed into a single day, and every one of those orders failed to
complete. A real operational event hiding in the data. A simple daily check
would have caught it the same day instead of it surfacing later."

**[SHOW]** the Vegas/Memphis numbers in the causal_analysis output.

---

## 4. What a deployer needs to know that accuracy alone wouldn't tell them (4:00–5:30)

"If I only reported a model accuracy number, none of this would show up.
Accuracy on what target? The model I did build to predict delivery time
only explains about 18% of what actually happens — most of the story isn't
in this data at all.

What a deployer actually needs to know: this tool can tell you, with a
margin of error, which blocks *look* short on drivers this month. It cannot
currently tell you that adding drivers there would help — and on the
evidence in front of me, the honest answer is probably not, not without
fixing the core metric first. I also built a hard stop into the code
itself — the tool can never move a real resource without a named human
approving it, logged with a timestamp. Here's that gate actually blocking
an unapproved move, live."

**[SHOW]** `delegation_gate.py` — the live BLOCKED output, then the approved
execution.

---

## 5. Close (5:30–6:00)

"The build was fast. The point of this course is the validation, and the
validation says: don't trust this tool to move real capacity yet. That's
not a failure of the assignment — reporting that honestly, instead of a
clean-looking accuracy number, is the actual deliverable."

**[END CARD]** Title, your name, repo link.

---

## Notes

- Total run time for the whole `run_all.py` pipeline is under 10 seconds —
  you can comfortably show every stage live rather than cutting to
  pre-recorded output. Cold, unscripted terminal output is stronger evidence
  than a narrated screenshot.
- If you're short on time, cut section 2 down to one line and spend the
  saved time on section 3 — that's the highest-value part of the whole
  video, and where most of the grade lives.

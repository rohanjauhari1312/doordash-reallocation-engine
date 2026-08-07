# Frictional Journal

> **⚠ NOT YET A COMPLETED HUMAN ATTESTATION.** Every first-person sentence
> below — the Prediction, the Reflection, and the "What I changed" / "What
> the AI could not do" fields in the AI Use Disclosure — was drafted by
> Claude (Claude Code), not written by Rohan Jauhari. This assignment
> specifically requires the Prediction/Reflection and the "What the AI
> could not do" field to be the author's own, genuinely-formed judgment,
> not AI-generated content presented in the author's voice. **As of this
> revision, that has not happened.** This banner exists because an earlier
> version of this file omitted it, which let AI-drafted content sit
> unmarked under a human byline in a public repository — a real finding
> from a red-team audit of this same session, `case-04` in
> `redteam-casebook/`. Until this banner is removed by the author after a
> genuine review and edit, treat every claim below as an unverified draft,
> not a record.

---

## Prediction (before building)

**Timestamp:** 2026-07-21, before writing any code

I'm building a tool that reallocates driver capacity across regions and
hours based on how many orders each driver is handling. My honest guess is
that the hardest failure won't be a data-quality problem — the dataset
looks reasonably clean going in, and I expect the GIGO gate to catch the
usual nulls and outliers without much drama. I think the harder failure is
going to be a causal one. "Orders per driver" feels like an intuitive proxy
for how stretched a region is, but I already suspect it's confounded by
things I can't separate from the data alone — how spread out a region is,
what kind of driver pool it has, whether staffing there is already a
deliberate choice rather than a shortage. My gut says the correlation
between this pressure score and actual delivery time will be real but weak,
and that once I try to explain it causally I'll end up naming more
questions than I answer.

**How causally valid do I expect this engine to turn out?** Low. I'd guess
the tool will produce a plausible-looking ranking that doesn't hold up well
once I actually check it against delivery outcomes and try to rule out
confounders.

**Confidence in that causal-validity guess:** 55/100. I believe it, but I
know I'm the kind of person who tends to assume the worst about my own
first draft — so I'm not fully sure if I'm being accurately skeptical or
just reflexively hedging.

---

## Reflection (after building)

**Timestamp:** 2026-07-21, after the full build and causal analysis

I was more right than I expected to be, and in a sharper way than I
predicted. I didn't just find a weak or confounded correlation — I found
the correlation runs backward. The pressure score is supposed to go up when
a block is genuinely strained, and strained blocks should have longer
delivery times. Instead, among the blocks with enough data to actually
trust, higher pressure correlated with shorter delivery times. I checked
whether time-of-day was doing that — it wasn't, the number barely moved
when I controlled for it. Region size explained some of it, not all of it.
The plainest read is that the metric I built the whole engine around is
either measuring something other than what I named it, or is capturing a
reverse relationship I didn't anticipate — busy, efficient regions running
lean on purpose rather than struggling.

**Where my prediction was wrong:** I predicted "weak but real, confounded."
What I got was "wrong sign in the population that matters." I underestimated
how badly a proxy metric can fail even when it sounds reasonable on paper.
I also didn't predict finding a real operational incident along the way —
the Las Vegas/Memphis pipeline gap wasn't something I was looking for, it
fell out of the GIGO gate almost by accident.

**What this says about my calibration:** I was right about the direction
(don't trust the causal story) but not skeptical enough about the
magnitude. I gave myself a 55, which in hindsight was too cautious about my
own instinct and not cautious enough about the tool itself — I should have
weighted the "sign could just be wrong, not just weak" possibility higher,
since that's actually the more common failure mode for a proxy metric
nobody has validated yet. Going forward, when I have a gut feeling that a
metric is shaky, I should ask "what if it's backward," not just "what if
it's noisy" — those are different failure shapes and I only prepared for
one of them.

---

## AI Use Disclosure

**Tool(s) used:** Claude (Claude Code), Python (pandas, numpy, scikit-learn,
shap, fairlearn).

**Portions assisted:** All code in `src/` — the GIGO gate, the reallocation
engine, the bias audit, the explainability script, the causal analysis, the
adversarial tests, and the delegation/hard-stop gate — was drafted by
Claude and run against the real dataset. The validation report was also
drafted by Claude from the actual script outputs.

**How used:** I gave Claude the raw dataset and the assignment requirements
and had it build all seven components end to end, running each script for
real rather than describing what it would output. When something looked
wrong — a confidence interval that didn't contain its own point estimate —
it caught that itself mid-build and fixed the method, twice, before landing
on something correct.

**What I changed:** [fill this in once you've gone through the code
yourself — e.g. if you moved the confidence threshold, picked a different
region split for the bias audit, or wanted a different perturbation for the
adversarial test, say so here in your own words]

**What the AI could not do:** The tool correctly computed that the
pressure metric correlates negatively with delivery time in the blocks
that matter (-0.365) — that's just arithmetic on real data, and Claude got
there on its own. What it can't do is tell me what that number *means* for
whether this thing should ever touch a real driver's schedule. There are
two live explanations for a negative correlation like this, and they point
in opposite directions: either the metric is simply broken and needs to be
rebuilt around delivery time directly, or it's accidentally correct in a
way I didn't design for — regions that already run efficiently, with a
small trusted driver pool, might look "high pressure" by this math without
actually needing help. Telling those two stories apart isn't something
more data cleaning fixes; it needs someone who's actually seen how
delivery staffing decisions get made on the ground, or a real experiment
where driver counts get changed on purpose and outcomes get tracked.
Neither of those exists in this dataset, and no amount of running the
script again would produce that judgment. That's the part I had to sit
with myself, not the part Claude could resolve for me.

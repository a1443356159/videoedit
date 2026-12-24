# Rewriting a pixel program from paired future observations

The original request is the user's only creative input. The host supplies observations and calls the renderer. Use the provided prediction step and history. The first row of a draft shows the early anchor and three frames from the preceding block. Subsequent rows are the current clean prediction in temporal order.

**Editor.** Choose the relationship most at risk. Write one pixel program that addresses it while preserving natural motion. A frame adjustment can follow the camera and leave local articulation alone. A contact correction can follow a short moving region. A surface correction can follow the same material across frames while correspondence remains reliable. Choose from visual evidence. Return a JSON object keyed by case with program and why. An empty program means leave the candidate unchanged.

**Independent rewrite arm.** Use the original observations and first program. Write one new program for the same goal without seeing any continuation.

**Feedback rewrite arm.** Use the same inputs plus the paired panel. Each block has a row marked 0 for no intervention and a row marked 1 for the first program. Compare how the same relationship evolves. Identify what persists, what returns and what new damage appears. Revise once from the original decision point. The new program replaces the earlier one.

**Verifier.** Use a fresh context. Inspect the prompt, common history and anonymous rows. Give the relative preference separately from strict acceptance. Protect existing natural motion even when framing improves. Keep the requested camera and physical relations. Explain the visual evidence and uncertainty. Use JSON per case with rank such as AB>C>D, pass listing acceptable letters or an empty string, and why. Freeze before seeing held-out evidence. Evaluate the unseen tail separately without changing the first vote.

The host keeps the branch mapping, other proposals, scores, future observations and failure labels private. For a plan, compare individual actions and the full combination against the same history and noise. Preserve only combinations actually rendered. Use the same final observation horizon across arms.

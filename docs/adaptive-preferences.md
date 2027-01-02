# Adaptive content preferences

In **API key routing**, open an active pool, select **Use my content preferences in Adaptive mode**, choose strengths for each model and save. This option starts off. A model's **General** strength can favor an economical model for short messages. Flicker does not infer prices or model quality.

## How the choice works

1. The usual budget, cooldown, membership and provider limits determine eligibility. Flicker computes the tightest remaining fraction for each eligible route.
2. With preferences enabled, a route needs at least 98% of the best remaining fraction to compete. For example, if the best has 50% left, a model with 49% can compete. One with 48% cannot.
3. Flicker checks the draft locally for length (1,200 characters or more), code, math and correction wording. A replacement in the last three exchanges also triggers the correction signal. General applies only when no other signal fires. These cues can miss a difficult request or misclassify a simple one.
4. The highest combined strength for the detected signals wins. Tied strengths use your explicit answer ratings for the same conversation, provider, model and signals. Useful and Correct each add one. Refusal and Incorrect each subtract one. Each signal's total stays between −10 and 10. Remaining ties use exact headroom, then the existing latency and rotation rules. Manual and Round robin ignore preferences.

Before each opted-in send, check the destination, headroom, signals and reason in the confirmation. Flicker checks the choice again while claiming the route. A change in signals or destination stops the send. A failed send never triggers an automatic retry. The selected provider receives the usual message and packed context. The preference scores and ratings stay local.

## Storage and reset

The browser stores model strengths for this archive and the last 128 opted-in answer entries per conversation, including unrated entries. Entries contain turn IDs, provider, model, signal labels and your optional rating. They exclude keys, message text and answers. Rating an answer here is separate from rating a recalled source in the inspector.

Use **Clear this conversation’s answer outcomes** in the routing panel to erase the current conversation's entries. Deleting the chat here also clears its entries in this browser. Disabling preferences stops their use and leaves saved choices intact. Clearing site data removes the browser's saved choices. These settings depend on the browser origin and archive path. A different port, browser or archive path has separate storage. They are outside archive backups and exports.

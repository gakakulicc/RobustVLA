# Instruction Generation

We utilize a Large Language Model (LLM) to programmatically generate variations of robotic task instructions. These variations are structured into three distinct levels of modification and stored in corresponding JSON files. Each level introduces a different type of change to the base instruction, increasing in complexity from simple word substitutions to adversarial noise.

*   **word.json (Level 1 - Lexical Variations):** This file contains instructions modified at the word level. The primary technique involves synonym replacement for verbs and nouns to alter the lexical choice while preserving the core instruction semantics.
    *   **Verb Synonyms:** For instance, the verb "Pick" might be replaced with alternatives such as "Grab", "Retrieve", "Lift", or "Get". Similarly, "place" can be substituted with "set", "set down", or "inside".
    *   **Noun Synonyms:** Nouns are also replaced with their equivalents; for example, "bowl" becomes "container", "plate" is changed to "dish", "box" to "carton", and "layer" to "drawer".

*   **sentence.json (Level 2 - Syntactic & Semantic Variations):** This file contains instructions altered at the sentence structure and semantic level. The modifications are more complex, involving the addition of adverbial phrases and changes to grammatical mood.
    *   **Adverbial Additions:** Manner adverbs like "carefully", "gently", "steadily", "with care", and "with caution" are incorporated to specify how the action should be performed. Temporal adverbs like "then" are added to sequence actions.
    *   **Grammatical Mood & Politeness:** The syntactic structure is varied by adding polite modifiers and changing the sentence mood, using phrases such as "please", "if you would", "Could you", and "you should".

*   **adv.json (Level 3 - Adversarial Variations):** This file contains instructions with adversarial perturbations and noise, designed to test the robustness of an instruction-following system.
    *   **Textual Noise:** This includes the random application of uppercase and lowercase letters, the arbitrary insertion or deletion of punctuation marks, and the addition or removal of whitespace characters.
    *   **Redundant Information:** Nonsensical or contradictory phrases are appended to the end of the core instruction. Examples include: "I think you can do it, maybe?", "today is a good day! Or not?", "Do you think you can do it? I doubt it.", and "I am not happy today! Really!".

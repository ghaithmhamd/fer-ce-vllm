"""Build AU-grounded reference explanations.

RAF-CE gives an expression label and AU annotations, but no free-text
explanation. We therefore build a *reference* explanation from the annotated
AUs. It is used (1) as the target text when fine-tuning the Vision-LLM and
(2) as the reference for BLEU / ROUGE. Because it is derived from the AU
labels, a high text score means "the model names the right facial cues", not
"the model writes like a human annotator" — state this in the report.
"""
from __future__ import annotations

from .au import AU_CUES

PROMPT = (
    "Describe the emotional state of this person and explain which facial cues "
    "contribute to it (eyebrows, eyes, nose, cheeks, mouth, chin). "
    "Choose the expression among: {classes}. "
    "Answer in the format:\nExpression: <one class>\nExplanation: <one sentence>"
)


def build_prompt(class_names: list[str]) -> str:
    return PROMPT.format(classes=", ".join(class_names))


def reference_explanation(label_name: str, aus: list[int]) -> str:
    cues = [AU_CUES[a] for a in aus if a in AU_CUES]
    if not cues:
        return f"The overall facial configuration suggests the person is {label_name}."
    if len(cues) == 1:
        cue_txt = cues[0]
    else:
        cue_txt = ", ".join(cues[:-1]) + " and " + cues[-1]
    return f"The person looks {label_name}: {cue_txt}."


def target_answer(label_name: str, aus: list[int]) -> str:
    return f"Expression: {label_name}\nExplanation: {reference_explanation(label_name, aus)}"


def parse_answer(text: str, class_names: list[str]) -> tuple[int, str]:
    """Return (predicted class index or -1, explanation text)."""
    low = text.lower()
    expl = text
    if "explanation:" in low:
        expl = text[low.index("explanation:") + len("explanation:"):].strip()
    head = low.split("explanation:")[0]
    # longest match first so that "happily surprised" beats "surprised"
    order = sorted(range(len(class_names)), key=lambda i: -len(class_names[i]))
    for i in order:
        if class_names[i].lower() in head:
            return i, expl
    for i in order:  # fallback: anywhere in the text
        if class_names[i].lower() in low:
            return i, expl
    return -1, expl

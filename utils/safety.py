import re
from dataclasses import dataclass


@dataclass(frozen=True)
class RedFlagMatch:
    category: str
    matched_phrase: str
    guidance: str


_RED_FLAG_RULES: list[tuple[str, str, str]] = [
    (
        "Potential Cardiac Emergency",
        r"\b(chest pain|chest pressure|chest tightness|crushing chest|squeezing chest|pain radiating to (?:my |the )?(?:left )?(?:arm|jaw|back))\b",
        "Chest pain or pressure can indicate a serious heart or lung emergency. Seek immediate emergency medical care.",
    ),
    (
        "Breathing Emergency",
        r"\b(shortness of breath|difficulty breathing|trouble breathing|can'?t breathe|cannot breathe|gasping for air|blue lips|turning blue)\b",
        "Severe or sudden breathing difficulty requires urgent medical evaluation right away.",
    ),
    (
        "Possible Stroke or Neurological Emergency",
        r"\b(sudden numbness|face drooping|facial drooping|slurred speech|sudden confusion|worst headache of my life|thunderclap headache|sudden vision loss|seizure|seizures)\b",
        "Sudden neurological symptoms can signal a stroke or serious brain event. Call emergency services immediately.",
    ),
    (
        "Severe Allergic Reaction",
        r"\b(throat closing|swelling of (?:my |the )?(?:throat|tongue|lips)|swollen tongue|swollen throat|anaphylaxis)\b",
        "Throat, lip, or tongue swelling can quickly block airways. Seek emergency help immediately and use an epinephrine auto-injector if prescribed.",
    ),
    (
        "Loss of Consciousness or Severe Bleeding",
        r"\b(fainted|passed out|loss of consciousness|unconscious|uncontrolled bleeding|coughing up blood|vomiting blood|severe head injury)\b",
        "Fainting, severe bleeding, or coughing/vomiting blood needs urgent in-person medical assessment.",
    ),
    (
        "Mental Health Crisis",
        r"\b(suicidal|want to die|kill myself|end my life|self[- ]harm|hurt myself)\b",
        "You are not alone—please contact your local emergency number or a crisis helpline (such as 988 in the US/Canada, or your country's crisis line) right now.",
    ),
    (
        "High-Risk Fever / Meningitis Sign",
        r"\b((?:stiff neck.{0,40}fever|fever.{0,40}stiff neck)|fever (?:over|above) (?:103|104|39\.5|40))\b",
        "A very high fever or fever accompanied by a stiff neck requires urgent medical attention.",
    ),
]

_NEGATION_PATTERN = re.compile(
    r"(?:\b(?:no|not|without|never|denies|denied|don't have|do not have|doesn't have|does not have)\s+)$",
    re.IGNORECASE,
)


def detect_red_flags(text: str) -> list[RedFlagMatch]:
    """Scan free-text symptoms for urgent clinical red-flag warning signs."""
    if not text or not text.strip():
        return []

    matches: list[RedFlagMatch] = []
    seen_categories: set[str] = set()

    for category, pattern, guidance in _RED_FLAG_RULES:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            prefix = text[max(0, match.start() - 25) : match.start()]
            if _NEGATION_PATTERN.search(prefix):
                continue
            if category not in seen_categories:
                seen_categories.add(category)
                matches.append(
                    RedFlagMatch(
                        category=category,
                        matched_phrase=match.group(0),
                        guidance=guidance,
                    )
                )
            break

    return matches

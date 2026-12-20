"""Explanations can change wording or evidence ordering, never change a score."""

from .llm import GenerationError

PHRASES = {
    "amount_spike": "The amount is at least eight times the prior median and at least 200 units.",
    "high_velocity": "At least eight earlier transactions occurred in the last hour.",
    "login_failures": "There were at least three failed logins.",
    "new_device_abroad": "This cross-border payment uses a new device.",
}


def explain(result, chat=None):
    score = result["risk_score"]
    decision = "Flagged for review" if result["suspicious"] else "Below the review threshold"
    header = f"{decision} at {score:g}/100."
    evidence = [f"The anomaly percentile is {result['percentile']:g}."] + [
        PHRASES[k] for k in result["rules"]
    ]
    default = header + " " + " ".join(evidence)
    if chat is None:
        return {"explanation": default, "source": "template"}
    alternative = f"Risk score {score:g}/100. {decision}."
    try:
        draft = chat(
            "Write an analyst summary. Start with one exact introduction, then use every evidence sentence once, strongest signal first. Join sentences with one space. Do not infer intent.",
            {
                "introductions": [header, alternative],
                "evidence": evidence,
                "points": result["rules"],
            },
        )
        # Validate a permutation of the actual evidence. No generated claims are added.
        if isinstance(draft, str):
            for lead in (header, alternative):
                if not draft.startswith(lead + " "):
                    continue
                remaining = draft[len(lead) + 1 :]
                unused = evidence.copy()
                while unused:
                    match = next(
                        (s for s in unused if remaining == s or remaining.startswith(s + " ")),
                        None,
                    )
                    if match is None:
                        break
                    remaining = remaining[len(match) :].lstrip(" ")
                    unused.remove(match)
                if not unused and not remaining:
                    return {"explanation": draft, "source": "llm"}
    except (GenerationError, TimeoutError):
        pass
    return {"explanation": default, "source": "fallback"}

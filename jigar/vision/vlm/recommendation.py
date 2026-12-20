DESCRIPTION_KEYS = ("description_1", "description_2", "description_3", "soft_description")


def resolve_recommendation(description, *, required=False, strategy="recommended"):
    if not isinstance(description, dict):
        raise ValueError("VLM description must be an object")
    if strategy not in ("recommended", "soft"):
        raise ValueError("description_strategy must be recommended or soft")
    if strategy == "soft":
        text = description.get("soft_description")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Missing text for soft_description")
        return dict(
            key="soft_description",
            text=text.strip(),
            source="configured_soft_description",
            fallback_reason=None,
        )
    missing = "recommended_description_key" not in description
    if missing and required:
        raise ValueError("Missing recommended_description_key in new VLM response")
    key = "soft_description" if missing else description["recommended_description_key"]
    if key not in DESCRIPTION_KEYS:
        raise ValueError("recommended_description_key must be one of " + ", ".join(DESCRIPTION_KEYS))
    text = description.get(key)
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Missing text for recommended description: " + key)
    return {
        "key": key,
        "text": text.strip(),
        "source": "legacy_soft_description_fallback" if missing else "vlm_recommendation",
        "fallback_reason": "missing_recommended_description_key" if missing else None,
    }

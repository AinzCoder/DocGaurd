import json

import pytest


def batch_response(prompt, single_response):
    marker = "BATCH_INPUT_JSON:\n"
    if marker not in prompt:
        return single_response(prompt)
    batch = json.loads(prompt.split(marker, 1)[1])
    results = []
    for symbol in batch["symbols"]:
        kind = symbol["kind"]
        if kind == "class":
            single_prompt = "Write factual Markdown documentation for this Java class"
        else:
            single_prompt = (
                f"Write factual Markdown documentation for this Java {kind}.\n"
                f"Method signature: {symbol['signature']}\n"
                f"{symbol['source']}"
            )
        text = single_response(single_prompt)
        if isinstance(text, str) and "**Parameters**" in text:
            for parameter in symbol["parameters"]:
                name = parameter.get("name")
                if name and f"- {name}:" not in text and f"- `{name}`:" not in text:
                    text = text.replace("**Parameters**", f"**Parameters**\n- {name}: Input value.", 1)
        results.append({"id": symbol["id"], "documentation": text})
    return json.dumps({"symbols": results})


@pytest.fixture(autouse=True)
def trusted_local_test_mode(monkeypatch):
    monkeypatch.setenv("DOCGUARD_MODE", "local")

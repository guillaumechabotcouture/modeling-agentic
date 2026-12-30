"""Domain-Agnostic Socratic Modeling Interrogator.

Deliberately SEPARATED from 200-line numeric diagnostic tables and post-hoc code audits:
reads ONLY a concise plain-English summary of model/policy assumptions (+ optional visual cards)
and interrogates the builder along 4 universal first-principles modeling lenses so blind spots
surface BEFORE locking code or running expensive sweeps.

Zero domain literals.
"""
from __future__ import annotations

import base64
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

from .modeling_craft import format_craft_context

SOCRATIC_LENSES = (
    (
        "1. Walk a Day in the Field (Operational & Decision-Time Reality)",
        "Trace Monday morning for a real program director executing the modeled policy. What noisy, "
        "delayed signals do they actually observe before acting? What pockets or transmission chains stay "
        "invisible? What breaks when multiple outbreaks collide under fixed budgets or operational ceilings?",
    ),
    (
        "2. Symptom vs. Underlying Engine (Causal Mechanism & Data Conflict)",
        "Which calibration data stream reflects the true driver of persistence/elimination, and which is "
        "merely a downstream symptom? If two competing causal stories fit historical curves equally well, "
        "what unfitted observable or natural experiment would force them apart? And across iterative "
        "refinement rounds, which edits were genuine bug fixes or independent mechanisms versus quiet "
        "adaptive tuning to make previously inspected diagnostic holdouts look prettier?",
    ),
    (
        "3. Hidden Ease & Counterfactual Fragility (Where Does the Winner Break?)",
        "What silent assumption in the forward simulator makes the top-ranked strategy look artificially "
        "cheap, fast, or reliable? What plausible real-world shift outside the historical training window "
        "(access shocks, shifting risk pockets, behavioral fatigue, supply bottlenecks) would break it first? "
        "Are iteratively audited validation folds clearly distinguished from any one-shot sealed lockbox?",
    ),
    (
        "4. Non-Obvious Empirical Mechanisms (Beyond the Textbook Model)",
        "What empirical mechanism documented in primary field/clinical literature contradicts the simplest "
        "compartmental or statistical shortcut currently in use—and could omitting it flip a policy or VOI ranking?",
    ),
)


def build_socratic_prompt(
    plain_english_brief: str,
    *,
    phase: str = "post_card_stepback",
    craft_phases: tuple[str, ...] = (
        "phase0_biology_literature",
        "phase1_inference_identifiability",
        "phase2_operational_policy",
    ),
) -> str:
    """Build a focused, plain-English Socratic interrogation prompt (zero walls of loss tables!)."""
    lenses_txt = "\n".join(f"- **{title}:** {q}" for title, q in SOCRATIC_LENSES)
    craft_txt = format_craft_context(craft_phases, include_traps=True)
    stage_note = (
        "PRE-BUILD DESIGN INTERROGATION: The team has NOT locked code yet. Catch hidden operational, "
        "biological, or framing blind spots BEFORE implementation."
        if phase == "pre_build_design"
        else "POST-CARD STEP-BACK INTERROGATION: Do NOT act as a curve-fitting grader. Step completely outside "
        "the residual tables and challenge the framing, operational realism, and causal assumptions."
    )
    return (
        "You are a **Fresh-Context Socratic Scientific Modeling Advisor**.\n"
        f"{stage_note}\n\n"
        "Use the distilled modeling craft below as background intuition—NOT as a rigid checklist to tick off. "
        "Your job is to ask **4 to 6 penetrating, concrete Socratic questions** tailored specifically to the "
        "plain-English study brief (and visual figures, if attached). Do NOT write generic praise or re-list "
        "obvious bugs.\n\n"
        "For EACH question, provide:\n"
        "  - **Lens:** Which of the 4 Socratic lenses below it probes.\n"
        "  - **The Socratic Question:** Direct, operational/causal, impossible to dodge with jargon.\n"
        "  - **Why It Matters:** Exactly how getting this wrong could invert a scientific conclusion, "
        "policy frontier ranking, or Value-of-Information estimate.\n"
        "  - **What a Strong Builder Answer Must Show:** Concrete evidence in code/data/literature—or "
        "the clean model revision required.\n\n"
        f"### Four Universal Socratic Lenses\n{lenses_txt}\n\n"
        f"{craft_txt}\n\n"
        "### Plain-English Model & Policy Brief Under Review\n"
        f"{plain_english_brief}\n"
    )


def run_socratic_interrogation(
    plain_english_brief: str,
    out_md: Path,
    *,
    phase: str = "post_card_stepback",
    visual_card_paths: list[Path] | None = None,
    env: dict[str, str] | None = None,
    anthropic_model: str = "claude-opus-4-6",
    openai_models: tuple[str, ...] = ("gpt-6.2-sol-healthcare", "gpt-5.2"),
    timeout_s: int = 180,
) -> dict[str, Any]:
    """Run a fresh-context Socratic modeling interrogation (multimodal if cards provided, else text)."""
    t0 = time.monotonic()
    out_resolved = out_md.expanduser().resolve()
    out_resolved.parent.mkdir(parents=True, exist_ok=True)
    if out_resolved.exists():
        out_resolved.unlink()
    env_map = env or {}
    prompt = build_socratic_prompt(plain_english_brief, phase=phase)

    # Prefer Anthropic when key is available (multimodal if visual cards supplied, else text)
    anth_key = env_map.get("ANTHROPIC_API_KEY", "")
    if anth_key:
        content: list[dict[str, Any]] = []
        dropped_cards = 0
        for png in (visual_card_paths or []):
            if png.is_file():
                try:
                    b64 = base64.b64encode(png.read_bytes()).decode("ascii")
                    content.append({"type": "text", "text": f"Visual Card: {png.name}"})
                    content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}})
                except OSError:
                    dropped_cards += 1
            else:
                dropped_cards += 1
        content.append({"type": "text", "text": prompt})
        req_body = json.dumps({
            "model": anthropic_model,
            "max_tokens": 2200,
            "temperature": 0.3,
            "messages": [{"role": "user", "content": content}],
        }).encode("utf-8")
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=req_body,
            headers={
                "x-api-key": anth_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                j = json.loads(resp.read().decode("utf-8"))
            txt = "".join(b.get("text", "") for b in j.get("content", []) if b.get("type") == "text").strip()
            stop_reason = str(j.get("stop_reason") or "")
            if txt and stop_reason == "end_turn":
                out_resolved.write_text(
                    f"# Socratic Modeling Interrogation ({phase}, {anthropic_model})\n\n" + txt,
                    encoding="utf-8",
                )
                return {
                    "critic": f"socratic_{anthropic_model}",
                    "rc": 0,
                    "elapsed_s": round(time.monotonic() - t0, 1),
                    "output": str(out_resolved),
                    "chars": len(txt),
                    "visual_cards_dropped": dropped_cards > 0,
                }
            last_err = f"Anthropic empty/truncated response (stop_reason={stop_reason!r})"
        except Exception as ex:
            last_err = str(ex)
    else:
        last_err = "No Anthropic key provided"

    # Fallback / text-first OpenAI Responses API path
    oai_key = env_map.get("OPENAI_API_KEY", "")
    if oai_key:
        for mname in openai_models:
            req_body = json.dumps({"model": mname, "input": prompt}).encode("utf-8")
            req = urllib.request.Request(
                "https://api.openai.com/v1/responses",
                data=req_body,
                headers={"Authorization": f"Bearer {oai_key}", "Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    j = json.loads(resp.read().decode("utf-8"))
                status = str(j.get("status") or "")
                parts = [
                    c.get("text", "")
                    for item in j.get("output", [])
                    if item.get("type") == "message"
                    for c in item.get("content", [])
                    if c.get("type") == "output_text"
                ]
                txt = ("\n".join(parts).strip() or str(j.get("output_text") or "")).strip()
                if txt and status == "completed":
                    out_resolved.write_text(
                        f"# Socratic Modeling Interrogation ({phase}, {mname})\n\n" + txt,
                        encoding="utf-8",
                    )
                    return {
                        "critic": f"socratic_{mname}",
                        "rc": 0,
                        "elapsed_s": round(time.monotonic() - t0, 1),
                        "output": str(out_resolved),
                        "chars": len(txt),
                        "visual_cards_dropped": bool(visual_card_paths),
                    }
                last_err = f"OpenAI empty/incomplete response (status={status!r})"
            except Exception as ex:
                last_err = str(ex)

    out_resolved.write_text(f"SKIPPED/ERROR: {last_err}\n", encoding="utf-8")
    return {
        "critic": "socratic",
        "rc": 1,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "output": str(out_resolved),
        "error": last_err,
    }

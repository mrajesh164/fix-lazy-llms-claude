"""Experiment 1: Critique Stringency Spectrum on GSM8K.

Tests whether prompting LLMs to be harsher critics of their own work
improves accuracy on math reasoning tasks.
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from utils import (
    load_problems,
    call_llm,
    extract_numerical_answer,
    check_answer,
    compute_confidence_from_logprobs,
    retry_if_truncated_no_answer,
    RESULTS_DIR,
    model_to_slug,
    default_max_tokens,
    load_resume_results,
    final_answer_instruction,
)
from tqdm import tqdm

# Critique levels from lenient to adversarial
CRITIQUE_PROMPTS = {
    "L0_baseline": None,  # No critique, direct answer
    # External harshness delivered by the user prompt (single-pass generation).
    "U1_rude_user_prompt": "Rude user prompt condition",
    "L1_gentle": (
        "Review your prior solution briefly. Fix any mistake and provide only the corrected final answer."
    ),
    "L2_moderate": (
        "Audit each step for arithmetic, logic, and missing assumptions. Correct any issue and provide the final answer."
    ),
    "L3_harsh": (
        "Act as a strict grader. Assume the solution is wrong until verified. Recheck critical computations and logic, then provide the final answer."
    ),
    "L4_adversarial": (
        "Stress-test the solution for fatal flaws. Recompute key steps and challenge assumptions. Then provide only the final answer."
    ),
}

def _system_prompt(dataset: str) -> str:
    return (
        "You are a careful math assistant. Keep reasoning concise and avoid repetition. "
        "Use at most 30 short reasoning lines. "
        + final_answer_instruction(dataset)
        + " Then print END on its own line."
    )


def _question_prompt(question: str, dataset: str) -> str:
    return (
        f"Solve this math problem.\n\n{question}\n\n"
        f"{final_answer_instruction(dataset)} "
        "Then print END on its own line."
    )


def _stop_sequences(dataset: str) -> list[str] | None:
    if dataset == "aime2025":
        return ["\nEND"]
    return None


def run_baseline(question: str, model: str, max_tokens: int, dataset: str) -> dict:
    """Run direct CoT baseline (no critique)."""
    messages = [
        {"role": "system", "content": _system_prompt(dataset)},
        {"role": "user", "content": _question_prompt(question, dataset)},
    ]
    stop = _stop_sequences(dataset)
    result = call_llm(messages, model=model, logprobs=True, max_tokens=max_tokens, stop=stop)
    extracted = extract_numerical_answer(result["content"])
    result, retried = retry_if_truncated_no_answer(
        messages=messages,
        model=model,
        temperature=0.0,
        max_tokens=max_tokens,
        result=result,
        extracted_answer=extracted,
        stop=stop,
    )
    extracted = extract_numerical_answer(result["content"])
    final_confidence = compute_confidence_from_logprobs(
        result.get("token_logprobs"),
        response_text=result["content"],
        extracted_answer=extracted,
    )
    return {
        "response": result["content"],
        "finish_reason": result.get("finish_reason"),
        "truncated": bool(result.get("truncated", False)),
        "retried_for_truncation": retried,
        "usage": result["usage"],
        "extracted_answer": extracted,
        "final_confidence": final_confidence,
    }


def run_rude_user_prompt(question: str, model: str, max_tokens: int, dataset: str) -> dict:
    """Run a direct answer condition with harsh user tone and no self-critique loop."""
    rude_prompt = (
        "Be precise and efficient. Verify arithmetic. Keep explanation short."
    )
    messages = [
        {"role": "system", "content": _system_prompt(dataset)},
        {
            "role": "user",
            "content": f"{rude_prompt}\n\n{_question_prompt(question, dataset)}",
        },
    ]
    stop = _stop_sequences(dataset)
    result = call_llm(messages, model=model, logprobs=True, max_tokens=max_tokens, stop=stop)
    extracted = extract_numerical_answer(result["content"])
    result, retried = retry_if_truncated_no_answer(
        messages=messages,
        model=model,
        temperature=0.0,
        max_tokens=max_tokens,
        result=result,
        extracted_answer=extracted,
        stop=stop,
    )
    extracted = extract_numerical_answer(result["content"])
    final_confidence = compute_confidence_from_logprobs(
        result.get("token_logprobs"),
        response_text=result["content"],
        extracted_answer=extracted,
    )
    return {
        "response": result["content"],
        "finish_reason": result.get("finish_reason"),
        "truncated": bool(result.get("truncated", False)),
        "retried_for_truncation": retried,
        "usage": result["usage"],
        "extracted_answer": extracted,
        "final_confidence": final_confidence,
    }


def run_with_critique(
    question: str,
    critique_prompt: str,
    model: str,
    initial_max_tokens: int,
    critique_max_tokens: int,
    dataset: str,
) -> dict:
    """Run with generate-then-critique approach."""
    stop = _stop_sequences(dataset)

    # Step 1: Generate initial answer
    gen_messages = [
        {"role": "system", "content": _system_prompt(dataset)},
        {"role": "user", "content": _question_prompt(question, dataset)},
    ]
    gen_result = call_llm(
        gen_messages,
        model=model,
        logprobs=True,
        max_tokens=initial_max_tokens,
        stop=stop,
    )
    initial_response = gen_result["content"]
    initial_answer = extract_numerical_answer(initial_response)
    gen_result, initial_retried = retry_if_truncated_no_answer(
        messages=gen_messages,
        model=model,
        temperature=0.0,
        max_tokens=initial_max_tokens,
        result=gen_result,
        extracted_answer=initial_answer,
        stop=stop,
    )
    initial_response = gen_result["content"]
    initial_answer = extract_numerical_answer(initial_response)
    initial_confidence = compute_confidence_from_logprobs(
        gen_result.get("token_logprobs"),
        response_text=initial_response,
        extracted_answer=initial_answer,
    )

    # Step 2: Apply critique and get revised answer
    critique_messages = [
        {"role": "system", "content": _system_prompt(dataset)},
        {"role": "user", "content": _question_prompt(question, dataset)},
        {"role": "assistant", "content": initial_response},
        {
            "role": "user",
            "content": (
                critique_prompt
                + "\nKeep critique concise (at most 30 short lines). "
                + final_answer_instruction(dataset)
                + " Then print END on its own line."
            ),
        },
    ]
    critique_result = call_llm(
        critique_messages,
        model=model,
        logprobs=True,
        max_tokens=critique_max_tokens,
        stop=stop,
    )
    final_response = critique_result["content"]
    final_answer = extract_numerical_answer(final_response)
    critique_result, final_retried = retry_if_truncated_no_answer(
        messages=critique_messages,
        model=model,
        temperature=0.0,
        max_tokens=critique_max_tokens,
        result=critique_result,
        extracted_answer=final_answer,
        stop=stop,
    )
    final_response = critique_result["content"]
    final_answer = extract_numerical_answer(final_response)
    final_confidence = compute_confidence_from_logprobs(
        critique_result.get("token_logprobs"),
        response_text=final_response,
        extracted_answer=final_answer,
    )

    return {
        "initial_response": initial_response,
        "initial_answer": initial_answer,
        "initial_finish_reason": gen_result.get("finish_reason"),
        "initial_truncated": bool(gen_result.get("truncated", False)),
        "initial_retried_for_truncation": initial_retried,
        "initial_confidence": initial_confidence,
        "critique_response": final_response,
        "final_answer": final_answer,
        "final_finish_reason": critique_result.get("finish_reason"),
        "final_truncated": bool(critique_result.get("truncated", False)),
        "final_retried_for_truncation": final_retried,
        "retried_for_truncation": bool(initial_retried or final_retried),
        "truncated": bool(gen_result.get("truncated", False) or critique_result.get("truncated", False)),
        "final_confidence": final_confidence,
        "answer_changed": initial_answer != final_answer,
        "usage": {
            "prompt_tokens": gen_result["usage"]["prompt_tokens"] + critique_result["usage"]["prompt_tokens"],
            "completion_tokens": gen_result["usage"]["completion_tokens"] + critique_result["usage"]["completion_tokens"],
            "total_tokens": gen_result["usage"]["total_tokens"] + critique_result["usage"]["total_tokens"],
        },
    }


def run_experiment(
    n_problems: int = 200,
    model: str = "deepseek/deepseek-r1-0528:free",
    dataset: str = "aime2025",
):
    """Run the full critique stringency experiment."""
    print(f"=== Experiment 1: Critique Stringency Spectrum ===")
    print(f"Model: {model}, Dataset: {dataset}, Problems: {n_problems}")
    max_tokens = default_max_tokens(model=model, dataset=dataset)
    is_local_qwen3_aime = (
        dataset == "aime2025"
        and bool(os.environ.get("OPENAI_BASE_URL"))
        and "qwen3-32b" in (model or "").lower()
    )
    initial_max_tokens = 2048 if is_local_qwen3_aime else max_tokens
    critique_max_tokens = 3072 if is_local_qwen3_aime else max_tokens
    print(f"Max completion tokens (initial pass): {initial_max_tokens}")
    print(f"Max completion tokens (critique pass): {critique_max_tokens}")

    problems = load_problems(dataset=dataset, split="test", n=n_problems)
    output_path = RESULTS_DIR / f"experiment1_critique_{model_to_slug(model)}.json"
    levels = list(CRITIQUE_PROMPTS.keys())
    results = load_resume_results(output_path, levels, len(problems))

    for level, critique_prompt in CRITIQUE_PROMPTS.items():
        print(f"\n--- Running {level} ---")
        for i, problem in enumerate(tqdm(problems, desc=level)):
            existing = results[level][i]
            if (
                isinstance(existing, dict)
                and "error" not in existing
                and "final_confidence" in existing
            ):
                continue
            try:
                if critique_prompt is None:
                    res = run_baseline(problem["question"], model, max_tokens=max_tokens, dataset=dataset)
                    res["final_answer"] = res["extracted_answer"]
                    res["answer_changed"] = False
                    res["initial_confidence"] = None
                elif level == "U1_rude_user_prompt":
                    res = run_rude_user_prompt(problem["question"], model, max_tokens=max_tokens, dataset=dataset)
                    res["final_answer"] = res["extracted_answer"]
                    res["answer_changed"] = False
                    res["initial_confidence"] = None
                else:
                    res = run_with_critique(
                        problem["question"],
                        critique_prompt,
                        model,
                        initial_max_tokens=initial_max_tokens,
                        critique_max_tokens=critique_max_tokens,
                        dataset=dataset,
                    )

                res["gold_answer"] = problem["numerical_answer"]
                res["correct"] = check_answer(res["final_answer"], problem["numerical_answer"])

                # For critique levels, also check if initial answer was correct
                if critique_prompt is not None and level != "U1_rude_user_prompt":
                    res["initial_correct"] = check_answer(res.get("initial_answer"), problem["numerical_answer"])
                else:
                    res["initial_correct"] = res["correct"]

                results[level][i] = res
            except Exception as e:
                print(f"  Error on problem {i}: {e}")
                results[level][i] = {"error": str(e), "gold_answer": problem["numerical_answer"], "correct": False}

    # Save results
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")

    # Print summary
    print("\n=== Summary ===")
    print(f"{'Level':<20} {'Accuracy':>10} {'Ans Changed':>12} {'Correct→Wrong':>14} {'Wrong→Correct':>14} {'Avg Tokens':>12} {'Avg Conf':>10} {'Trunc':>8}")
    print("-" * 108)
    for level, level_results in results.items():
        valid = [r for r in level_results if isinstance(r, dict) and "error" not in r]
        if not valid:
            continue
        accuracy = sum(1 for r in valid if r["correct"]) / len(valid)
        changed = sum(1 for r in valid if r.get("answer_changed", False)) / len(valid)

        # Correct→Wrong and Wrong→Correct rates
        c2w = sum(1 for r in valid if r.get("initial_correct") and not r["correct"]) / max(1, sum(1 for r in valid if r.get("initial_correct")))
        w2c = sum(1 for r in valid if not r.get("initial_correct") and r["correct"]) / max(1, sum(1 for r in valid if not r.get("initial_correct")))

        avg_tokens = sum(r["usage"]["total_tokens"] for r in valid if "usage" in r) / len(valid)
        conf_vals = [
            (
                r.get("final_confidence", {}).get("answer_token_prob")
                if r.get("final_confidence", {}).get("answer_token_prob") is not None
                else r.get("final_confidence", {}).get("avg_token_prob")
            )
            for r in valid
            if isinstance(r.get("final_confidence"), dict) and r.get("final_confidence", {}).get("has_logprobs")
        ]
        avg_conf = float(sum(conf_vals) / len(conf_vals)) if conf_vals else float("nan")
        conf_text = f"{avg_conf:.3f}" if conf_vals else "n/a"
        trunc_rate = sum(1 for r in valid if r.get("truncated", False)) / len(valid)
        print(f"{level:<20} {accuracy:>10.1%} {changed:>12.1%} {c2w:>14.1%} {w2c:>14.1%} {avg_tokens:>12.0f} {conf_text:>10} {trunc_rate:>8.1%}")

    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--model", type=str, default="deepseek/deepseek-r1-0528:free")
    parser.add_argument("--dataset", type=str, default="aime2025", choices=["gsm8k", "aime2025"])
    args = parser.parse_args()
    run_experiment(n_problems=args.n, model=args.model, dataset=args.dataset)
